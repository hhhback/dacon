"""Validate source presets and reject ambiguous saved training settings."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.config import EXPERIMENTS, make_config as _make_config, read_config


def make_config(experiment="dl", overrides=None):
    """Keep v1 regression fixtures explicitly on the legacy protocol."""
    return _make_config(experiment, {"protocol": "legacy", **(overrides or {})})


class ExperimentConfigTests(unittest.TestCase):
    def test_presets_retain_meaningful_notebook_differences(self) -> None:
        baseline = make_config("baseline")
        self.assertEqual((baseline.model, baseline.scaler, baseline.cv_mode), ("conv1d", "none", "kfold"))
        self.assertEqual((baseline.target_iqr, baseline.patience), (1.5, 5))
        self.assertEqual(baseline.row_offsets, {"CASE_43": 787})
        dl, sliding, weather, ylog = (make_config(name) for name in ("dl", "sliding", "sliding_weather", "y_log"))
        self.assertEqual((dl.model, dl.target_transform), ("textcnn1d", "log1p"))
        self.assertEqual((sliding.model, sliding.window_width), ("textcnn2d", 5))
        self.assertEqual((weather.target_transform, weather.target_iqr, weather.target_clip), ("identity", 1.0, "lower"))
        self.assertEqual((ylog.model, ylog.input_iqr), ("bilstm", 3.0))
        self.assertEqual(make_config("flow_stacking").target_outlier_iqr, 5.0)
        self.assertEqual(make_config("neighbors").scaler, "robust")
        for config in (dl, sliding, weather, ylog):
            self.assertEqual(config.scaling_scope, "train")
            self.assertEqual(config.window_layout, "notebook")
            self.assertEqual(config.window_scope, "case")

    def test_saved_configs_roundtrip_without_reapplying_default_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for experiment in EXPERIMENTS:
                with self.subTest(experiment=experiment):
                    original = make_config(experiment, {"seed": 42, "epochs": 3})
                    path.write_text(json.dumps(original.to_dict(), ensure_ascii=False), encoding="utf-8")
                    self.assertEqual(read_config(path).to_dict(), original.to_dict())
            path.write_text(json.dumps({"experiment": "sliding", "protocol": "legacy", "scaling_scope": "fold", "window_scope": "fold"}), encoding="utf-8")
            restored = read_config(path)
            self.assertEqual((restored.scaling_scope, restored.window_scope, restored.window_width), ("fold", "fold", 5))

    def test_presets_do_not_share_mutable_exclusion_lists(self) -> None:
        first = make_config("dl")
        second = make_config("dl")
        first.excluded_dates["CASE_43"].append("2022-03-22")
        self.assertEqual(second.excluded_dates["CASE_43"], ["2022-03-21"])

    def test_unknown_keys_conflicting_experiment_and_nonobject_json_fail(self) -> None:
        for overrides in ({"batch_sze": 4}, {"experiment": "baseline"}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                make_config("dl", overrides)
        with self.assertRaises(ValueError):
            make_config("unimplemented_image_model")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                read_config(path)

    def test_invalid_integer_and_boolean_settings_fail(self) -> None:
        invalid = {
            "samples_per_day": [0, -1, True, 1.5],
            "folds": [1, False],
            "seed": [-1, 2**32, True],
            "patience": [-1, True],
            "neighbor_drop_top": [-1, 0.5],
            "n_jobs": [0, True],
            "deterministic": [0, "false"],
        }
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    make_config("dl", {key: value})

    def test_required_learning_rate_and_optional_weights_reject_invalid_numbers(self) -> None:
        for key in ("learning_rate", "input_iqr", "target_iqr", "target_outlier_iqr"):
            for value in (-1, 0, True, float("nan"), float("inf"), "0.1"):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    make_config("dl", {key: value})
        with self.assertRaises(ValueError):
            make_config("dl", {"learning_rate": None})
        self.assertIsNone(make_config("dl", {"input_iqr": None}).input_iqr)

    def test_choices_schema_and_case_rules_are_validated(self) -> None:
        overrides = [
            {"scaler": "mystery"},
            {"feature_columns": []},
            {"feature_columns": ["temperature", "temperature"]},
            {"model_names": ["ridge", 1]},
            {"excluded_dates": {"CASE_01": "2022-01-01"}},
            {"excluded_dates": {"CASE_01": ["2022-02-30"]}},
            {"row_offsets": {"CASE_01": -1}},
            {"row_offsets": {"CASE_01": True}},
        ]
        for values in overrides:
            with self.subTest(values=values), self.assertRaises(ValueError):
                make_config("dl", values)

    def test_experiment_family_and_sliding_cv_incompatibility_fail_early(self) -> None:
        for experiment, overrides in [
            ("tutorial", {"model": "bilstm"}),
            ("neighbors", {"model": "stacking"}),
            ("dl", {"model": "stacking"}),
            ("sliding", {"cv_mode": "kfold"}),
            ("tutorial", {"window_width": 5}),
        ]:
            with self.subTest(experiment=experiment, overrides=overrides), self.assertRaises(ValueError):
                make_config(experiment, overrides)


if __name__ == "__main__":
    unittest.main()
