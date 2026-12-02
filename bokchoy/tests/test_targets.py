"""Verify fitted clipping, target inversion and unsafe-value handling."""

from __future__ import annotations

import json
import pickle
import unittest

import numpy as np

from src.targets import TargetTransform


class TargetTransformTests(unittest.TestCase):
    def test_log1p_round_trip_preserves_negative_valid_rates_and_shape(self) -> None:
        y = np.array([[-0.75], [0.0], [0.2], [2.5]])
        transform = TargetTransform("log1p").fit(y)
        transformed = transform.transform(y)
        self.assertEqual(transformed.shape, y.shape)
        np.testing.assert_allclose(transform.inverse(transformed), y, atol=1e-12)
        self.assertLess(transform.inverse(np.array([-0.2]))[0], 0)

    def test_iqr_bounds_fit_training_values_and_are_reused(self) -> None:
        train = np.array([0.0, 1.0, 2.0, 3.0, 100.0])
        transform = TargetTransform(iqr_weight=1.5).fit(train)
        self.assertEqual(transform.lower_bound_, -2.0)
        self.assertEqual(transform.upper_bound_, 6.0)
        np.testing.assert_array_equal(transform.transform(np.array([-100.0, 50.0])), [-2.0, 6.0])
        # Inference inversion must not apply training-label clipping.
        np.testing.assert_array_equal(transform.inverse(np.array([-100.0, 50.0])), [-100.0, 50.0])

    def test_weather_lower_only_clip_preserves_large_training_values(self) -> None:
        transform = TargetTransform(iqr_weight=1.0, clip="lower").fit(np.array([0, 1, 2, 3, 100]))
        np.testing.assert_array_equal(transform.transform(np.array([-5, 1000])), [-1, 1000])

    def test_unfitted_and_invalid_values_fail(self) -> None:
        for method in ("transform", "inverse"):
            with self.assertRaises(RuntimeError):
                getattr(TargetTransform(), method)(np.array([1.0]))
        for invalid in (np.array([]), np.array([np.nan]), np.array([np.inf]), np.ones((2, 2))):
            with self.assertRaises(ValueError):
                TargetTransform().fit(invalid)
        for invalid in (np.array([-1.0]), np.array([-2.0])):
            with self.assertRaises(ValueError):
                TargetTransform("log1p").fit(invalid)
        fitted = TargetTransform("log1p").fit(np.array([0.0, 1.0]))
        with self.assertRaises(ValueError):
            fitted.transform(np.array([-1.0]))
        with self.assertRaisesRegex(ValueError, "overflow"):
            fitted.inverse(np.array([1000.0]))

    def test_config_and_serialization(self) -> None:
        for weight in (-1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                TargetTransform(iqr_weight=weight)
        for params in ({"kind": "log"}, {"clip": "none"}):
            with self.assertRaises(ValueError):
                TargetTransform(**params)
        transform = TargetTransform("log1p", iqr_weight=1.5).fit(np.array([0.1, 0.2, 0.3]))
        recovered = pickle.loads(pickle.dumps(transform))
        np.testing.assert_array_equal(recovered.transform(np.array([0.2])), transform.transform(np.array([0.2])))
        self.assertTrue(json.loads(json.dumps(transform.to_dict()))["fitted"])

    def test_original_unit_fold_mean_differs_from_inverse_of_log_mean(self) -> None:
        transform = TargetTransform("log1p").fit(np.array([0.0, 1.0]))
        fold_a = np.array([0.0, 1.0])
        fold_b = np.array([1.0, 2.0])
        original_unit_mean = np.mean([transform.inverse(fold_a), transform.inverse(fold_b)], axis=0)
        transformed_mean = transform.inverse(np.mean([fold_a, fold_b], axis=0))
        self.assertTrue(np.all(original_unit_mean > transformed_mean))


if __name__ == "__main__":
    unittest.main()
