"""Strict stacking regression tests using real fold-owned preprocessing."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression

from src.config import make_config
from src.models.temporal_stacking import TemporalStackingEnsemble
from src.temporal_data import DailySample


def settings(experiment="tutorial", **extra):
    values = {
        "protocol": "temporal", "inner_folds": 3,
        "model_names": ["ridge", "decision_tree"], "best_n": 2,
        "samples_per_day": 4, "sample_period_minutes": 360,
        "feature_policy": "numeric", "excluded_dates": {}, "row_offsets": {},
    }
    values.update(extra)
    return make_config(experiment, values)


def samples(days=24, case_count=2):
    result = []
    for case in range(case_count):
        for day, target in enumerate(pd.date_range("2024-01-02", periods=days)):
            times = pd.date_range(target - pd.Timedelta(days=1), periods=4, freq="6h")
            frame = pd.DataFrame({
                "sensor_a": day + case * 0.2 + np.arange(4) * 0.1,
                "sensor_b": np.cos(day / 3) + case * 0.01 + np.arange(4) * 0.03,
                "time": np.repeat(float(day), 4),
            }, index=times)
            result.append(DailySample(
                index=len(result), case_id=f"CASE_{case}", row_index=day,
                target_time=target, source_start=times[0], source_end=times[-1],
                frame=frame, y=float(0.1 + day * 0.02 + case * 0.01),
            ))
    return result


class TemporalStackingTests(unittest.TestCase):
    def test_oof_warmup_is_nan_and_final_meta_uses_only_covered_raw_labels(self):
        data = samples()
        model = TemporalStackingEnsemble(settings()).fit(data)
        self.assertEqual(int((~model.oof_mask_).sum()), 12)
        self.assertTrue(np.isnan(model.oof_predictions_[~model.oof_mask_]).all())
        self.assertTrue(np.isfinite(model.oof_predictions_[model.oof_mask_]).all())
        self.assertEqual(model.report_["meta_train_rows"], int(model.oof_mask_.sum()))
        labels = np.asarray([sample.y for sample in data])
        expected = LinearRegression(n_jobs=1).fit(
            model._meta_features(model.oof_predictions_[model.oof_mask_]), labels[model.oof_mask_],
        )
        np.testing.assert_allclose(model.meta_model_.coef_, expected.coef_)
        np.testing.assert_allclose(model.meta_model_.intercept_, expected.intercept_)
        for fold in model.report_["inner_folds"]:
            self.assertLess(pd.Timestamp(fold["train_target_max"]), pd.Timestamp(fold["validation_target_min"]))
            self.assertLess(pd.Timestamp(fold["train_target_max"]), pd.Timestamp(fold["validation_source_end_min"]))
            self.assertLess(pd.Timestamp(fold["train_source_end_max"]), pd.Timestamp(fold["validation_source_start_min"]))

    def test_validation_features_and_targets_do_not_change_first_fold_fitted_state(self):
        data = samples()
        cfg = settings(model_names=["ridge"], best_n=1)
        before = TemporalStackingEnsemble(cfg).fit(data)
        validation_date = pd.Timestamp(before.report_["inner_folds"][0]["validation_target_min"])
        altered = []
        for sample in data:
            if sample.target_time >= validation_date:
                frame = sample.frame.copy(deep=True)
                frame["sensor_a"] += 1000
                altered.append(replace(sample, frame=frame, y=sample.y + 100))
            else:
                altered.append(deepcopy(sample))
        after = TemporalStackingEnsemble(cfg).fit(altered)
        self.assertEqual(joblib.hash(before.fold_models_[0].preprocessor), joblib.hash(after.fold_models_[0].preprocessor))
        self.assertEqual(before.fold_models_[0].target.to_dict(), after.fold_models_[0].target.to_dict())
        original_prefix = [sample for sample in data if sample.target_time < validation_date]
        np.testing.assert_allclose(
            before.fold_models_[0].predictions(original_prefix, ["ridge"]),
            after.fold_models_[0].predictions(original_prefix, ["ridge"]),
        )

    def test_flow_preserves_single_mean_meta_feature_and_uses_inner_tuning(self):
        model = TemporalStackingEnsemble(settings("flow_stacking")).fit(samples())
        self.assertEqual(model.meta_model_.n_features_in_, 1)
        self.assertEqual(model.report_["meta_mode"], "mean")
        self.assertEqual(set(model.report_["prefix_tuning_rmse_rate"]), {"1", "2"})
        self.assertGreater(model.report_["selection_meta_train_rows"], 0)
        self.assertGreater(model.report_["tuning_rows"], 0)
        self.assertEqual(model.report_["target_evaluation_scale"], "raw_rate")

    def test_validation_leading_missing_values_use_available_observation_prefix(self):
        data = samples(case_count=1)
        # For 24 dates and 3 inner folds, date 6 is the first validation date.
        first_validation = 6
        frame = data[first_validation].frame.copy(deep=True)
        frame[["sensor_a", "sensor_b"]] = np.nan
        data[first_validation] = replace(data[first_validation], frame=frame)
        model = TemporalStackingEnsemble(settings(model_names=["ridge"], best_n=1)).fit(data)
        state = model.fold_models_[0]
        prefix = data[:12]
        expected = state.predictions(prefix, ["ridge"])[first_validation, 0]
        isolated = state.predictions([data[first_validation]], ["ridge"])[0, 0]
        self.assertNotAlmostEqual(float(expected), float(isolated), places=7)
        self.assertAlmostEqual(float(model.oof_predictions_[first_validation, 0]), float(expected), places=12)

    def test_log_transform_inverts_each_fold_before_meta_and_joblib_round_trip(self):
        data = samples()
        model = TemporalStackingEnsemble(settings(target_transform="log1p")).fit(data)
        query = [replace(sample, y=None) for sample in data[-5:]]
        manual_columns = []
        for name in model.selected_names_:
            values = []
            for state in model.fold_models_:
                feature = state.preprocessor.transform(query)
                transformed = state.models[name].predict(feature)
                values.append(np.expm1(transformed))
            manual_columns.append(np.mean(values, axis=0))
        expected = model.meta_model_.predict(model._meta_features(np.column_stack(manual_columns)))
        np.testing.assert_allclose(model.predict(query), expected, rtol=1e-12, atol=1e-12)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "temporal.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
            np.testing.assert_allclose(restored.predict(query), expected, rtol=1e-12, atol=1e-12)
            self.assertEqual(restored.report_, model.report_)

    def test_repeat_fits_are_deterministic_and_empty_queries_are_valid(self):
        data = samples(days=16)
        first = TemporalStackingEnsemble(settings()).fit(data)
        second = TemporalStackingEnsemble(settings()).fit(data)
        self.assertEqual(first.selected_names_, second.selected_names_)
        np.testing.assert_allclose(first.predict(data[-4:]), second.predict(data[-4:]), rtol=0, atol=0)
        self.assertEqual(first.predict([]).shape, (0,))

    def test_invalid_training_samples_and_unfitted_predict_are_rejected(self):
        with self.assertRaises(NotFittedError):
            TemporalStackingEnsemble(settings()).predict(samples(days=1))
        data = samples(days=8)
        failures = [[], data + [data[0]], [replace(data[0], y=None), *data[1:]],
                    [replace(data[0], row_index=None), *data[1:]],
                    [replace(data[0], source_end=data[0].target_time), *data[1:]]]
        for invalid in failures:
            with self.subTest(size=len(invalid)), self.assertRaises(ValueError):
                TemporalStackingEnsemble(settings()).fit(invalid)
        with self.assertRaises(ValueError):
            TemporalStackingEnsemble(make_config("tutorial", {"protocol": "legacy"})).fit(data)


if __name__ == "__main__":
    unittest.main()
