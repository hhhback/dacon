"""Focused regression tests for OOF stacking and persisted inference."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import NotFittedError

from src.models.stacking import MODEL_NAMES, StackingEnsemble, make_estimator


class StackingTests(unittest.TestCase):
    """Exercise distinct inference modes and common silent-data errors."""

    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(2026)
        cls.X = rng.normal(size=(48, 4))
        cls.y = 0.7 * cls.X[:, 0] - 1.2 * cls.X[:, 2] + rng.normal(0, 0.05, 48)

    def make_model(self, **kwargs: object) -> StackingEnsemble:
        options = {
            "model_names": ["ridge", "decision_tree"], "n_splits": 3,
            "best_n": 2, "seed": 1011,
        }
        options.update(kwargs)
        return StackingEnsemble(**options)

    def test_registry_preserves_original_models(self) -> None:
        self.assertEqual(len(MODEL_NAMES), 28)
        self.assertEqual(len(set(MODEL_NAMES)), 28)
        for name in MODEL_NAMES:
            if name not in {"xgboost", "lightgbm", "catboost"}:
                self.assertTrue(hasattr(make_estimator(name), "fit"))

    def test_concat_prediction_and_roundtrip(self) -> None:
        model = self.make_model().fit(self.X, self.y[:, None])
        expected = model.predict(self.X[:7])
        self.assertEqual(expected.shape, (7,))
        self.assertEqual(model.meta_model_.n_features_in_, 2)
        self.assertTrue(np.isfinite(expected).all())
        self.assertLess(np.sqrt(np.mean((expected - self.y[:7]) ** 2)), 1.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stacking.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
            np.testing.assert_allclose(restored.predict(self.X[:7]), expected, rtol=0, atol=0)

    def test_flow_mean_uses_one_meta_feature_and_searches_prefixes(self) -> None:
        model = self.make_model(meta_mode="mean", select_best_count=True).fit(self.X, self.y)
        self.assertEqual(model.meta_model_.n_features_in_, 1)
        self.assertEqual(set(model.report_["prefix_holdout_rmse"]), {"1", "2"})
        self.assertIn(len(model.selected_names_), (1, 2))
        predictions = np.column_stack([
            np.mean([fold.predict(self.X) for fold in model.fold_models_[name]], axis=0)
            for name in model.selected_names_
        ])
        manual = model.meta_model_.predict(predictions.mean(axis=1, keepdims=True))
        np.testing.assert_allclose(model.predict(self.X), manual)

    def test_seed_is_reproducible_and_folds_are_distinct_objects(self) -> None:
        first = self.make_model().fit(self.X, self.y)
        second = self.make_model().fit(self.X, self.y)
        self.assertEqual(first.selected_names_, second.selected_names_)
        np.testing.assert_allclose(first.predict(self.X), second.predict(self.X), rtol=0, atol=0)
        for folds in first.fold_models_.values():
            self.assertEqual(len({id(fold.estimator) for fold in folds}), 3)
            self.assertEqual(len({id(fold.scaler) for fold in folds}), 3)

    def test_train_scaler_scope_and_identity_scaler(self) -> None:
        shared = self.make_model(scaling_scope="train").fit(self.X, self.y)
        for folds in shared.fold_models_.values():
            for fold in folds:
                np.testing.assert_allclose(fold.scaler.mean_, self.X.mean(axis=0))
        identity = self.make_model(scaler="none").fit(self.X, self.y)
        self.assertTrue(all(fold.scaler is None for folds in identity.fold_models_.values() for fold in folds))
        self.assertTrue(np.isfinite(identity.predict(self.X)).all())

    def test_invalid_values_shapes_and_names(self) -> None:
        invalid = self.X.copy()
        invalid[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            self.make_model().fit(invalid, self.y)
        with self.assertRaisesRegex(ValueError, "shape"):
            self.make_model().fit(self.X, np.column_stack((self.y, self.y)))
        with self.assertRaisesRegex(ValueError, "duplicates"):
            self.make_model(model_names=["ridge", "ridge"]).fit(self.X, self.y)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            self.make_model(model_names=["missing"]).fit(self.X, self.y)
        with self.assertRaisesRegex(ValueError, "fewer than"):
            self.make_model(n_splits=10).fit(self.X[:8], self.y[:8])
        with self.assertRaisesRegex(ValueError, "n_neighbors=5"):
            self.make_model(model_names=["knn"], n_splits=2).fit(self.X[:8], self.y[:8])
        with self.assertRaises(NotFittedError):
            self.make_model().predict(self.X)
        fitted = self.make_model().fit(self.X, self.y)
        with self.assertRaisesRegex(ValueError, "Expected 4 features"):
            fitted.predict(self.X[:, :3])


if __name__ == "__main__":
    unittest.main()
