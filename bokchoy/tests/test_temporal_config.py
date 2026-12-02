"""Safe-default configuration and explicit compatibility protocol checks."""

import unittest

from src.config import make_config


class TemporalConfigTests(unittest.TestCase):
    def test_default_is_temporal_for_regressors_and_legacy_is_explicit(self):
        for experiment in ("baseline", "dl", "sliding", "sliding_weather", "y_log", "tutorial", "flow_stacking"):
            cfg = make_config(experiment)
            self.assertEqual((cfg.protocol, cfg.scaling_scope, cfg.missing, cfg.window_scope), ("temporal", "fold", "ffill", "case"))
            self.assertTrue(cfg.deterministic)
            legacy = make_config(experiment, {"protocol": "legacy"})
            self.assertEqual(legacy.protocol, "legacy")
        self.assertEqual(make_config("neighbors").protocol, "legacy")

    def test_conflicting_temporal_policies_fail_instead_of_being_ignored(self):
        for override in ({"scaling_scope": "train"}, {"missing": "bfill"}, {"missing": "interpolate"}, {"window_scope": "fold"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                make_config("sliding", override)
        with self.assertRaises(ValueError):
            make_config("neighbors", {"protocol": "temporal"})

    def test_exact_cadence_and_new_numeric_boolean_settings_are_validated(self):
        cfg = make_config("dl", {"samples_per_day": 32, "sample_period_minutes": 45})
        self.assertEqual(cfg.samples_per_day * cfg.sample_period_minutes, 1440)
        for override in ({"samples_per_day": 32}, {"temporal_folds": 0}, {"inner_folds": 1}, {"gap_days": -1},
                         {"forecast_horizon_days": 0}, {"weather_lag_days": -1}, {"max_tensor_mb": 0},
                         {"purge_overlap": "false"}, {"refit_full": 1}, {"allow_positional_schema": 1}, {"protocol": []}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                make_config("dl", override)


if __name__ == "__main__":
    unittest.main()
