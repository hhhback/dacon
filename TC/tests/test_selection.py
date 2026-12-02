"""Test exact sampling and gain aggregation without requiring LightGBM."""

import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import StandardScaler

from src.selection import GainFeatureSelector, _make_gain_model


class FakeGainModel:
    """Supply column/order-dependent gains, including ties and zeroes."""

    samples = []

    def fit(self, frame, y):
        type(self).samples.append(frame.columns.tolist())
        self.gains = np.array([(int(name[1:]) % 4) * (i + 1) for i, name in enumerate(frame.columns)], dtype=float)
        self.booster_ = self
        return self

    def feature_importance(self, kind):
        if kind != "gain":
            raise AssertionError("The source ranks gain, not split counts.")
        return self.gains


class FeatureSelectionTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(np.arange(300).reshape(10, 30), columns=[f"f{i}" for i in range(30)])
        self.y = np.arange(10, dtype=float)
        FakeGainModel.samples = []

    def test_sampling_and_aggregation_match_literal_source(self):
        old_state = np.random.get_state()
        try:
            feature_imp = pd.DataFrame()
            for iteration in range(8):
                np.random.seed(42 + iteration)
                sample = self.frame.sample(n=20, axis=1)
                model = FakeGainModel().fit(sample, self.y)
                item = pd.DataFrame(sorted(zip(model.feature_importance("gain"), sample.columns)), columns=["Value", "Feature"])
                feature_imp = pd.concat([feature_imp, item], axis=0)
            expected_samples = list(FakeGainModel.samples)
            reference = feature_imp.groupby("Feature")["Value"].mean().sort_values(ascending=False)
        finally:
            np.random.set_state(old_state)
        FakeGainModel.samples = []
        rng_before = np.random.get_state()
        with patch("src.selection._make_gain_model", side_effect=lambda seed, jobs: FakeGainModel()) as factory:
            fitted = GainFeatureSelector(n_iterations=8, top_k=12, model_seed=811, n_jobs=1).fit(self.frame, self.y)
        self.assertEqual(FakeGainModel.samples, expected_samples)
        self.assertEqual(fitted.selected_features_, reference.iloc[:12].index.tolist())
        pd.testing.assert_frame_equal(fitted.importance_, reference.rename_axis("Feature").reset_index())
        self.assertTrue(all(call.args == (811, 1) for call in factory.call_args_list))
        rng_after = np.random.get_state()
        self.assertEqual(rng_before[0], rng_after[0])
        np.testing.assert_array_equal(rng_before[1], rng_after[1])
        self.assertEqual(rng_before[2:], rng_after[2:])
        selected = fitted.transform(self.frame[self.frame.columns[::-1]])
        pd.testing.assert_frame_equal(selected, self.frame[fitted.selected_features_])

    def test_unseen_features_are_not_implicitly_assigned_zero(self):
        with patch("src.selection._make_gain_model", return_value=FakeGainModel()):
            fitted = GainFeatureSelector(n_iterations=1, sample_size=5, top_k=100).fit(self.frame, self.y)
        self.assertEqual(len(fitted.selected_features_), 5)
        self.assertEqual(len(fitted.importance_), 5)

    def test_real_lightgbm_matches_notebook_selection_and_rescaling(self):
        try:
            from lightgbm import LGBMRegressor
        except ImportError:
            self.skipTest("LightGBM is not installed; baseline-only environment.")

        rng = np.random.RandomState(23)
        raw = pd.DataFrame(rng.normal(size=(160, 30)), columns=[f"f{i}" for i in range(30)])
        target = 7.0 * raw["f0"].to_numpy() - 3.0 * raw["f1"].to_numpy() + rng.normal(scale=0.1, size=160)
        scaled = pd.DataFrame(StandardScaler().fit_transform(raw), columns=raw.columns)
        old_state = np.random.get_state()
        try:
            feature_imp = pd.DataFrame()
            with contextlib.redirect_stdout(io.StringIO()):
                for iteration in range(4):
                    np.random.seed(42 + iteration)
                    sample = scaled.sample(n=20, axis=1)
                    model = LGBMRegressor(n_jobs=1, random_state=42)
                    model.fit(sample, target)
                    item = pd.DataFrame(
                        sorted(zip(model.booster_.feature_importance("gain"), sample.columns)),
                        columns=["Value", "Feature"],
                    )
                    feature_imp = pd.concat([feature_imp, item], axis=0)
                reference = feature_imp.groupby("Feature")["Value"].mean().sort_values(ascending=False)
                fitted = GainFeatureSelector(n_iterations=4, top_k=12, n_jobs=1).fit(scaled, target)
        finally:
            np.random.set_state(old_state)

        self.assertGreater((reference > 0).sum(), 1)
        pd.testing.assert_frame_equal(fitted.importance_, reference.rename_axis("Feature").reset_index())
        self.assertEqual(fitted.selected_features_, reference.iloc[:12].index.tolist())
        # Cell 22 returns to raw engineered values, selects columns, and refits
        # the scaler; it does not scale the already-scaled selection table again.
        expected = StandardScaler().fit_transform(raw.loc[:, reference.iloc[:12].index])
        actual = StandardScaler().fit_transform(fitted.transform(raw))
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14)

    def test_invalid_arguments_fail_before_importing_lightgbm(self):
        with self.assertRaises(NotFittedError):
            GainFeatureSelector().transform(self.frame)
        for kwargs in ({"sample_size": 31}, {"n_iterations": 0}, {"top_k": 0}, {"sampling_seed": -1}, {"n_jobs": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GainFeatureSelector(**kwargs).fit(self.frame, self.y)
        invalid = self.frame.astype(float)
        invalid.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            GainFeatureSelector().fit(invalid, self.y)

    def test_all_seeds_and_flag_types_are_validated(self):
        for kwargs in (
            {"model_seed": -1}, {"model_seed": 2**32}, {"model_seed": True},
            {"sampling_seed": 2**32 - 1, "n_iterations": 2},
            {"deterministic": 1}, {"stable_ranking": "yes"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GainFeatureSelector(**kwargs).fit(self.frame, self.y)

    def test_complex_inputs_targets_and_gains_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "real numeric"):
            GainFeatureSelector().fit(self.frame.astype(complex), self.y)
        with self.assertRaisesRegex(ValueError, "real numeric"):
            GainFeatureSelector().fit(self.frame, self.y.astype(complex) + 1j)
        with self.assertRaisesRegex(ValueError, "real numeric"):
            GainFeatureSelector().fit(self.frame, self.y.astype(str))
        fake = Mock()
        fake.booster_.feature_importance.return_value = np.ones(20, dtype=complex) + 1j
        with patch("src.selection._make_gain_model", return_value=fake), self.assertRaisesRegex(ValueError, "invalid real feature gains"):
            GainFeatureSelector(n_iterations=1).fit(self.frame, self.y)

    def test_stable_ranking_breaks_gain_ties_by_feature_name(self):
        fake = Mock()
        fake.booster_.feature_importance.return_value = np.zeros(30)
        with patch("src.selection._make_gain_model", return_value=fake):
            fitted = GainFeatureSelector(n_iterations=1, sample_size=30, top_k=30, stable_ranking=True).fit(self.frame, self.y)
        self.assertEqual(fitted.selected_features_, sorted(self.frame.columns))

    def test_deterministic_factory_keeps_legacy_parameters_unchanged(self):
        constructor = Mock()
        with patch.dict(sys.modules, {"lightgbm": SimpleNamespace(LGBMRegressor=constructor)}):
            _make_gain_model(42, 1)
            constructor.assert_called_once_with(n_jobs=1, random_state=42)
            constructor.reset_mock()
            _make_gain_model(811, 2, deterministic=True)
            constructor.assert_called_once_with(n_jobs=2, random_state=811, deterministic=True, force_col_wise=True)
        with patch("src.selection._make_gain_model", return_value=FakeGainModel()) as factory:
            GainFeatureSelector(n_iterations=1, deterministic=True, n_jobs=1).fit(self.frame, self.y)
        factory.assert_called_once_with(42, 1, deterministic=True)

    def test_failed_refit_clears_previous_ranking(self):
        with patch("src.selection._make_gain_model", return_value=FakeGainModel()):
            selector = GainFeatureSelector(n_iterations=1).fit(self.frame, self.y)
        with patch("src.selection._make_gain_model", side_effect=RuntimeError("training failed")), self.assertRaisesRegex(RuntimeError, "training failed"):
            selector.fit(self.frame, self.y)
        with self.assertRaises(NotFittedError):
            selector.transform(self.frame)


if __name__ == "__main__":
    unittest.main()
