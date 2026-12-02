"""Verify fold isolation, training-only filters, grouped splits, and inference."""

import pickle
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import TrainingConfig
from src.features import FeatureEngineer
from src.fold_model import FoldLocalStacking, FoldPreprocessor


def cheap_estimators(variant, seed, n_jobs):
    return [
        ("bagging", DecisionTreeRegressor(max_depth=3, random_state=seed)),
        ("extra_trees", ExtraTreesRegressor(n_estimators=3, max_depth=3, random_state=seed, n_jobs=1)),
        ("random_forest", LinearRegression()),
    ]


class TrackingSelector:
    calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, frame, y):
        type(self).calls.append((frame.index.tolist(), np.asarray(y).copy(), self.kwargs))
        centered = frame.to_numpy() - frame.to_numpy().mean(axis=0)
        scores = np.abs(centered.T @ (y - np.mean(y)))
        ranking = sorted(range(frame.shape[1]), key=lambda i: (-scores[i], frame.columns[i]))
        self.selected_features_ = [frame.columns[i] for i in ranking[: self.kwargs["top_k"]]]
        return self


class FoldLocalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(19)
        self.X = pd.DataFrame(rng.uniform(0.5, 4.0, size=(36, 24)), columns=[f"x{i}" for i in range(24)], index=np.arange(100, 136))
        self.y = np.arange(36, dtype=float) + rng.normal(scale=0.1, size=36)
        self.baseline = self.X.assign(number_of_elements=2.0, mean_atomic_mass=self.X["x0"])
        TrackingSelector.calls = []

    def config(self, variant="feature-engineering", **kwargs):
        return TrainingConfig(
            variant=variant, cv=3, seed=42, n_jobs=1, cv_mode="fold-local",
            selection_iterations=2, selection_sample_size=20, selection_top_k=6, **kwargs,
        )

    def test_feature_engineer_scalers_and_supervised_selector_see_only_train_rows(self):
        engineer_rows = []
        scaler_rows = []
        original_engineer_fit = FeatureEngineer.fit
        original_scaler_fit = StandardScaler.fit

        def record_engineer(instance, frame):
            engineer_rows.append(frame.index.tolist())
            return original_engineer_fit(instance, frame)

        def record_scaler(instance, frame, y=None, sample_weight=None):
            scaler_rows.append(frame.index.tolist())
            return original_scaler_fit(instance, frame, y, sample_weight=sample_weight)

        with patch("src.fold_model.make_base_estimators", side_effect=cheap_estimators), patch("src.fold_model.GainFeatureSelector", TrackingSelector), patch.object(FeatureEngineer, "fit", record_engineer), patch.object(StandardScaler, "fit", record_scaler):
            model = FoldLocalStacking(self.config()).fit(self.X, self.y)
        self.assertEqual(len(engineer_rows), 3)
        self.assertEqual(len(scaler_rows), 6)
        self.assertEqual(len(TrackingSelector.calls), 3)
        for fold, details in enumerate(model.fold_details_):
            fit_indices = details["fit_indices"]
            expected_labels = self.X.index[fit_indices].tolist()
            self.assertEqual(engineer_rows[fold], expected_labels)
            self.assertEqual(scaler_rows[2 * fold], expected_labels)
            self.assertEqual(scaler_rows[2 * fold + 1], expected_labels)
            seen_labels, seen_targets, options = TrackingSelector.calls[fold]
            self.assertEqual(seen_labels, expected_labels)
            np.testing.assert_array_equal(seen_targets, self.y[fit_indices])
            self.assertTrue(options["deterministic"])
            self.assertTrue(options["stable_ranking"])
            self.assertFalse(set(fit_indices) & set(details["valid_indices"]))
            np.testing.assert_allclose(model.fold_bundles_[fold].preprocessor.selection_scaler_.mean_, self.X.iloc[fit_indices].mean().to_numpy())

    def test_heldout_targets_do_not_change_that_folds_oof_or_training_filter(self):
        first_train, first_valid = next(KFold(n_splits=3, shuffle=True, random_state=42).split(self.X))
        changed = self.y.copy()
        changed[first_valid] += 100000.0
        for variant, frame in (("feature-engineering", self.X), ("baseline", self.baseline)):
            with self.subTest(variant=variant), patch("src.fold_model.make_base_estimators", side_effect=cheap_estimators), patch("src.fold_model.GainFeatureSelector", TrackingSelector):
                original = FoldLocalStacking(self.config(variant, filter_max_target=True)).fit(frame, self.y)
                perturbed = FoldLocalStacking(self.config(variant, filter_max_target=True)).fit(frame, changed)
            np.testing.assert_allclose(original.oof_predictions_[first_valid], perturbed.oof_predictions_[first_valid], rtol=0, atol=0)
            self.assertEqual(original.fold_details_[0]["fit_indices"], perturbed.fold_details_[0]["fit_indices"])
            self.assertEqual(original.oof_predictions_.shape, (len(frame), 3))
            self.assertTrue(original.training_mask_.all())
            if variant == "baseline":
                expected = first_train[self.y[first_train] != self.y[first_train].max()]
                self.assertEqual(original.fold_details_[0]["fit_indices"], expected.tolist())

    def test_group_folds_never_split_a_group(self):
        groups = np.repeat([f"group{i}" for i in range(12)], 3)
        with patch("src.fold_model.make_base_estimators", side_effect=cheap_estimators):
            model = FoldLocalStacking(self.config("baseline", group_column="material", filter_max_target=False)).fit(self.baseline, self.y, groups)
        seen = []
        for details in model.fold_details_:
            self.assertFalse(set(groups[details["train_indices"]]) & set(groups[details["valid_indices"]]))
            self.assertEqual(details["splitter"], "GroupKFold")
            seen.extend(details["valid_indices"])
        self.assertEqual(sorted(seen), list(range(len(self.X))))
        with self.assertRaisesRegex(ValueError, "distinct groups"):
            FoldLocalStacking(self.config("baseline")).fit(self.baseline, self.y, np.zeros(len(self.X)))

    def test_saved_fold_preprocessors_drive_manual_average_and_roundtrip(self):
        with patch("src.fold_model.make_base_estimators", side_effect=cheap_estimators):
            model = FoldLocalStacking(self.config("baseline", filter_max_target=False)).fit(self.baseline, self.y)
        test = self.baseline.iloc[:7, ::-1].copy()
        fold_predictions = []
        for bundle in model.fold_bundles_:
            matrix = bundle.preprocessor.transform(test)
            fold_predictions.append(np.column_stack([estimator.predict(matrix) for estimator in bundle.estimators]))
        manual_features = np.mean(np.stack(fold_predictions), axis=0)
        np.testing.assert_allclose(model.transform(test), manual_features, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(model.predict(test), model.meta_model_.predict(manual_features), rtol=1e-14, atol=1e-14)
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(restored.predict(test), model.predict(test))
        with self.assertRaisesRegex(ValueError, "schema mismatch"):
            restored.predict(test.drop(columns=[test.columns[0]]))

    def test_empty_training_filter_is_actionable_and_can_be_disabled(self):
        constant = np.ones(len(self.X))
        with self.assertRaisesRegex(ValueError, "--keep-max-target"):
            FoldLocalStacking(self.config("baseline", filter_max_target=True)).fit(self.baseline, constant)
        with patch("src.fold_model.make_base_estimators", side_effect=cheap_estimators):
            fitted = FoldLocalStacking(self.config("baseline", filter_max_target=False)).fit(self.baseline, constant)
        np.testing.assert_allclose(fitted.oof_predictions_, 1.0)

    def test_failed_refit_does_not_leave_previous_predictors_available(self):
        config = self.config("baseline", filter_max_target=False)
        with patch("src.fold_model.make_base_estimators", side_effect=cheap_estimators):
            fitted = FoldLocalStacking(config).fit(self.baseline, self.y)
        invalid = self.baseline.copy()
        invalid.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            fitted.fit(invalid, self.y)
        with self.assertRaises(NotFittedError):
            fitted.predict(self.baseline)
        preprocessor = FoldPreprocessor(config).fit(self.baseline, self.y)
        with self.assertRaises(ValueError):
            preprocessor.fit(invalid, self.y)
        with self.assertRaises(NotFittedError):
            preprocessor.transform(self.baseline)


if __name__ == "__main__":
    unittest.main()
