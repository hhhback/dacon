"""Focused tests for leakage, time causality, persistence, and output safety."""

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wind_speed.artifacts import load_artifact, save_artifact
from wind_speed.config import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN, TIME_COLUMN, TrainConfig
from wind_speed.io import atomic_write, check_outputs, ensure_distinct_paths, normalized_path, read_csv, write_csv
from wind_speed.models import fit_safe_oof, make_base_models
from wind_speed.pipeline import train_pipeline
from wind_speed.preprocessing import FoldPreprocessor, inverse_target, log_target, make_scaler
from wind_speed.splits import inner_splits, outer_split, parse_timestamps, prepare_training_order

from test_wind_speed import synthetic_data


def temporal_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Include timestamp ties, shuffled input rows, and unordered future inputs."""
    rng = np.random.RandomState(16)
    train = pd.DataFrame(rng.normal(size=(72, 8)), columns=FEATURE_COLUMNS)
    train[TIME_COLUMN] = ["morning", "afternoon", "night"] * 24
    train[ID_COLUMN] = [f"TRAIN_{i}" for i in range(len(train))]
    train[TARGET_COLUMN] = np.exp(1 + 0.2 * train["월"] + rng.normal(0, 0.05, len(train)))
    train["observed_at"] = np.repeat(pd.date_range("2024-01-01", periods=24, freq="D").strftime("%Y-%m-%dT00:00:00"), 3)
    test = train.iloc[:4].drop(columns=[TARGET_COLUMN]).copy()
    test[ID_COLUMN] = ["T3", "T1", "T4", "T2"]
    test["observed_at"] = ["2024-02-03", "2024-02-01", "2024-02-04", "2024-02-02"]
    return train.sample(frac=1, random_state=9).reset_index(drop=True), test.reset_index(drop=True)


class SafeProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = synthetic_data()
        cls.config = TrainConfig(cv=3, best_n=2, n_jobs=1)
        cls.artifact, cls.metrics = train_pipeline(cls.train, cls.config)

    def test_fold_preprocessing_uses_only_fold_training_rows(self):
        plan = inner_splits(self.train, self.config)
        first = next(iter(self.artifact.base_models.values()))[0].preprocessor
        train_index, validation_index = plan.folds[0]
        self.assertEqual(first.fit_row_count, len(train_index))
        np.testing.assert_allclose(first.scaler.mean_, first.encode(self.train.iloc[train_index]).mean(axis=0))
        self.assertNotEqual(first.scaler.mean_[0], self.train[FEATURE_COLUMNS[0]].mean())
        unique = self.train.copy()
        unique[TIME_COLUMN] = [f"category_{i}" for i in range(len(unique))]
        prep = FoldPreprocessor.fit(unique.iloc[train_index], "standard")
        self.assertTrue(np.all(prep.encode(unique.iloc[validation_index])[:, 2] == -1))

    def test_safe_robust_is_real_robust_scaler(self):
        self.assertIsInstance(make_scaler("robust"), RobustScaler)

    def test_holdout_targets_do_not_choose_models(self):
        _, holdout_index, _ = outer_split(self.train, self.config)
        altered = self.train.copy()
        altered.loc[holdout_index, TARGET_COLUMN] *= 1000
        _, metrics = train_pipeline(altered, self.config)
        self.assertEqual(metrics["selected_model_names"], self.metrics["selected_model_names"])
        self.assertEqual(metrics["base_development_oof_mae"], self.metrics["base_development_oof_mae"])
        self.assertGreater(metrics["validation_selected_models_mae"], self.metrics["validation_selected_models_mae"])

    def test_reported_holdout_metric_uses_selected_columns(self):
        train_index, valid_index, _ = outer_split(self.train, self.config)
        development = self.train.iloc[train_index].reset_index(drop=True)
        holdout = self.train.iloc[valid_index].reset_index(drop=True)
        y = log_target(development)
        plan = inner_splits(development, self.config)
        estimators = make_base_models(self.config)
        selected = self.metrics["selected_model_names"]
        pairs = [fit_safe_oof(estimators[name], development, y, plan=plan, config=self.config, evaluation=holdout, retain_models=False) for name in selected]
        meta = LinearRegression().fit(np.hstack([result.oof for result in pairs]), y)
        predicted = inverse_target(meta.predict(np.hstack([result.evaluation_mean for result in pairs])))
        expected = mean_absolute_error(inverse_target(log_target(holdout)), predicted)
        self.assertAlmostEqual(self.metrics["validation_selected_models_mae"], expected, places=12)
        self.assertEqual(self.metrics["validation_model_names"], selected)

    def test_retraining_and_batched_persistence_are_deterministic(self):
        another, _ = train_pipeline(self.train, self.config)
        expected = self.artifact.predict(self.test)
        np.testing.assert_array_equal(another.predict(self.test), expected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            save_artifact(self.artifact, path)
            restored = load_artifact(path)
            np.testing.assert_array_equal(restored.predict(self.test, batch_size=2), expected)
            with self.assertRaises(FileExistsError):
                save_artifact(self.artifact, path)
            save_artifact(self.artifact, path, overwrite=True)

    def test_version_mismatch_and_v1_are_clear_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            save_artifact(self.artifact, path)
            payload = joblib.load(path)
            payload["artifact"].metadata["versions"]["scikit-learn"] = "0.0.0"
            joblib.dump(payload, path)
            with self.assertRaisesRegex(ValueError, "runtime version mismatch"):
                load_artifact(path)
            with warnings.catch_warnings(record=True) as caught:
                load_artifact(path, allow_version_mismatch=True)
            self.assertTrue(caught)
            joblib.dump({"format": "wind-speed-stacking-v1", "artifact": None}, path)
            with self.assertRaisesRegex(ValueError, "Retrain v1"):
                load_artifact(path)

    def test_feature_conversion_is_batched(self):
        import wind_speed.preprocessing as preprocessing

        original = preprocessing.validate_features
        batch_sizes = []
        def record(frame):
            batch_sizes.append(len(frame))
            return original(frame)
        with patch.object(preprocessing, "validate_features", side_effect=record):
            self.artifact.predict(self.test, batch_size=2)
        self.assertLessEqual(max(batch_sizes), 2)

    def test_corrupted_joblib_and_fitted_schema_are_readable_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            path.write_bytes(b"not a joblib artifact")
            with self.assertRaisesRegex(ValueError, "Cannot read model artifact"):
                load_artifact(path)
            save_artifact(self.artifact, path, overwrite=True)
            payload = joblib.load(path)
            first = next(iter(payload["artifact"].base_models.values()))[0]
            first.preprocessor.scaler.n_features_in_ = 7
            joblib.dump(payload, path)
            with self.assertRaisesRegex(ValueError, "scaler.*feature count"):
                load_artifact(path)
            first.preprocessor = None
            joblib.dump(payload, path)
            with self.assertRaisesRegex(ValueError, "preprocessor.*invalid type"):
                load_artifact(path)


class TemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = temporal_data()
        cls.config = TrainConfig(cv=3, best_n=1, n_jobs=1, split="time", time_column="observed_at", gap_groups=1)
        cls.artifact, cls.metrics = train_pipeline(cls.train, cls.config)

    def test_grouped_forward_order_and_gap(self):
        ordered, _ = prepare_training_order(self.train, self.config)
        timestamps = parse_timestamps(ordered, "observed_at")
        groups = pd.DatetimeIndex(timestamps.drop_duplicates())
        outer_train, outer_valid, _ = outer_split(ordered, self.config)
        for train_index, valid_index in [(outer_train, outer_valid), *inner_splits(ordered, self.config).folds]:
            training = timestamps.iloc[train_index]
            validation = timestamps.iloc[valid_index]
            self.assertLess(training.max(), validation.min())
            self.assertFalse(set(training).intersection(validation))
            gap = groups.get_loc(validation.min()) - groups.get_loc(training.max()) - 1
            self.assertEqual(gap, 1)
            for stamp in validation.unique():
                self.assertEqual(int((validation == stamp).sum()), int((timestamps == stamp).sum()))

    def test_warmup_is_nan_and_excluded_from_meta(self):
        ordered, _ = prepare_training_order(self.train, self.config)
        plan = inner_splits(ordered, self.config)
        result = fit_safe_oof(DecisionTreeRegressor(random_state=42), ordered, log_target(ordered), plan=plan, config=self.config)
        self.assertTrue(np.isnan(result.oof[~plan.oof_mask]).all())
        self.assertTrue(np.isfinite(result.oof[plan.oof_mask]).all())
        self.assertEqual(self.metrics["final_meta_rows"], int(plan.oof_mask.sum()))
        self.assertEqual(self.metrics["final_warmup_excluded_rows"], int((~plan.oof_mask).sum()))
        self.assertGreater(self.metrics["development_warmup_excluded_rows"], 0)

    def test_future_inference_preserves_input_order(self):
        expected = self.artifact.predict(self.test)
        order = [2, 0, 3, 1]
        permuted = self.artifact.predict(self.test.iloc[order], batch_size=1)
        np.testing.assert_array_equal(permuted, expected[order])
        invalid = self.test.copy()
        invalid.loc[0, "observed_at"] = self.metrics["split_audit"]["training_cutoff"]
        # Keep awareness consistent in this deliberately retrospective input.
        invalid["observed_at"] = pd.to_datetime(invalid["observed_at"], format="ISO8601", utc=True)
        with self.assertRaisesRegex(ValueError, "strictly after"):
            self.artifact.predict(invalid)
        with self.assertRaisesRegex(ValueError, "Missing required"):
            self.artifact.predict(self.test.drop(columns="observed_at"))

    def test_time_requires_full_valid_nonmixed_timestamps(self):
        for values in [[1, 2], ["01-01", "01-02"], ["2024-02-30", "2024-03-01"], [None, "2024-01-01"], ["2024-01-01", "2024-01-02T00:00:00Z"]]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                parse_timestamps(pd.DataFrame({"timestamp": values}), "timestamp")
        parsed = parse_timestamps(pd.DataFrame({"timestamp": ["2024-01-01T09:00:00+09:00", "2024-01-01T00:00:00Z"]}), "timestamp")
        self.assertEqual(parsed.iloc[0], parsed.iloc[1])

    def test_insufficient_timestamp_groups(self):
        ordered, _ = prepare_training_order(self.train, self.config)
        with self.assertRaisesRegex(ValueError, "Insufficient timestamp groups"):
            inner_splits(ordered.iloc[:6], self.config)
        with self.assertRaisesRegex(ValueError, "explicit full timestamp"):
            TrainConfig(split="time").validate()


class InputAndOutputTests(unittest.TestCase):
    def test_configuration_rejects_bool_fraction_and_invalid_ranges(self):
        for changes in [{"cv": True}, {"cv": 2.5}, {"best_n": 0}, {"seed": -1}, {"n_jobs": 0}, {"gap_groups": -1}, {"holdout_fraction": float("nan")}, {"holdout_fraction": True}, {"predict_batch_size": 0}, {"predict_batch_size": True}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(TrainConfig(), **changes).validate()

    def test_duplicate_csv_headers_and_extra_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            for text in ["ID,x,x\nA,1,2\n", "ID,x\nA,1,2\n", "ID,x\nA,1\nB,2,3\n"]:
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text), self.assertRaises(ValueError):
                    read_csv(path)
            path.write_text("ID,x\n001,1\n002,2\n", encoding="utf-8")
            self.assertEqual(read_csv(path)[ID_COLUMN].tolist(), ["001", "002"])

    def test_hardlink_and_home_aliases_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            path.write_text("ID,x\nA,1\n", encoding="utf-8")
            alias = Path(directory) / "alias.csv"
            os.link(path, alias)
            with self.assertRaisesRegex(ValueError, "overwrite an input"):
                ensure_distinct_paths([path], [alias])
            self.assertEqual(normalized_path("~"), Path.home().resolve())
            with self.assertRaises(ValueError):
                ensure_distinct_paths([Path.home() / "wind_alias_test.csv"], ["~/wind_alias_test.csv"])

    def test_atomic_failure_keeps_original_and_overwrite_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.csv"
            path.write_text("original", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_csv(pd.DataFrame({"a": [1]}), path)
            def fail(temporary):
                temporary.write_text("partial", encoding="utf-8")
                raise RuntimeError("simulated write failure")
            with self.assertRaises(RuntimeError):
                atomic_write(path, fail, overwrite=True)
            self.assertEqual(path.read_text(encoding="utf-8"), "original")
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_output_ancestry_and_existing_file_parents_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.joblib"
            descendant = model / "metrics.json"
            with self.assertRaisesRegex(ValueError, "parents/children"):
                ensure_distinct_paths([], [model, descendant])
            model.write_bytes(b"existing model")
            with self.assertRaisesRegex(ValueError, "parent is not a directory"):
                check_outputs([descendant])

    def test_nonfinite_exp_predictions_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            inverse_target(np.array([1000.0]))


if __name__ == "__main__":
    unittest.main()
