"""Synthetic CSV-to-artifact-to-submission checks without TensorFlow."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

from src.config import make_config as _make_config
from src.pipeline import predict, train
from src.preprocessing import FEATURE_COLUMNS


def make_config(experiment="dl", overrides=None):
    """Keep v1 regression fixtures explicitly on the legacy protocol."""
    return _make_config(experiment, {"protocol": "legacy", **(overrides or {})})


class TabularPipelineTests(unittest.TestCase):
    """Exercise saved feature state and standalone output across source families."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.input_dir = cls.root / "train_input"
        cls.target_dir = cls.root / "train_target"
        cls.test_dir = cls.root / "test_input"
        cls.template_dir = cls.root / "sample_submission"
        for directory in (cls.input_dir, cls.target_dir, cls.test_dir, cls.template_dir):
            directory.mkdir()
        cls.n_days = 8
        for case_number in range(1, 7):
            cls._write_case(cls.input_dir, cls.target_dir, f"CASE_{case_number:02d}", case_number, training=True)
        for case_number in range(1, 3):
            cls._write_case(cls.test_dir, cls.template_dir, f"TEST_{case_number:02d}", case_number + 6, training=False)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    @classmethod
    def _write_case(
        cls, input_dir: Path, target_dir: Path, case_id: str, case_number: int, *, training: bool,
    ) -> None:
        """Write canonical sensors, float-valued varying features and daily labels."""
        n_minutes = cls.n_days * 4
        row = np.arange(n_minutes, dtype=np.float64)
        timestamps = pd.date_range("2024-03-01", periods=n_minutes, freq="6h")
        sensors: dict[str, object] = {"시간": timestamps.strftime("%Y-%m-%d %H:%M:%S")}
        for index, name in enumerate(FEATURE_COLUMNS[1:], start=1):
            sensors[name] = (
                case_number * 0.27 + index * 0.13 + row * (0.011 + index * 0.0002)
                + np.sin(row * (0.17 + index * 0.002)) * 0.03
            )
        pd.DataFrame(sensors).to_csv(input_dir / f"{case_id}.csv", index=False, encoding="utf-8-sig")
        target_time = pd.date_range("2024-03-02", periods=cls.n_days, freq="D")
        rates = 0.25 + case_number * 0.017 + np.arange(cls.n_days) * 0.021
        template = pd.DataFrame({
            "시간": target_time.strftime("%Y-%m-%d"),
            "rate": rates if training else ["ignored-template-value"] * cls.n_days,
            "row_key": [f"{case_id}-day-{index + 1}" for index in range(cls.n_days)],
        })
        template.to_csv(target_dir / f"{case_id}.csv", index=False, encoding="utf-8-sig")

    def _fit(self, experiment: str):
        overrides = {"samples_per_day": 4, "folds": 2, "best_n": 2,
                     "model_names": ["ridge", "decision_tree"], "neighbor_drop_top": 2}
        config = make_config(experiment, overrides)
        destination = self.root / self._testMethodName / "artifact"
        manifest = train(config, self.input_dir, self.target_dir, destination)
        saved = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, manifest)
        self.assertEqual(manifest["training_rows"], self.n_days * 6)
        self.assertEqual(manifest["training_cases"], [f"CASE_{i:02d}" for i in range(1, 7)])
        self.assertTrue((destination / "preprocessor.joblib").is_file())
        self.assertTrue((destination / "target.joblib").is_file())
        self.assertTrue((destination / "metrics.json").is_file())
        return destination, manifest

    def _assert_submission(self, path: Path) -> pd.DataFrame:
        expected = pd.read_csv(self.template_dir / path.name)
        actual = pd.read_csv(path)
        self.assertEqual(actual.columns.tolist(), expected.columns.tolist())
        self.assertEqual(actual["시간"].tolist(), expected["시간"].tolist())
        self.assertEqual(actual["row_key"].tolist(), expected["row_key"].tolist())
        self.assertEqual(len(actual), self.n_days)
        self.assertTrue(np.isfinite(actual["rate"].to_numpy(dtype=float)).all())
        return actual

    def test_tutorial_train_reload_predict_and_preserve_template(self) -> None:
        artifact, manifest = self._fit("tutorial")
        model = joblib.load(artifact / manifest["model_file"])
        self.assertEqual(model.meta_mode, "concat")
        self.assertEqual(model.meta_model_.n_features_in_, 2)
        first = predict(artifact, self.test_dir, self.template_dir, artifact.parent / "prediction_1")
        second = predict(artifact, self.test_dir, self.template_dir, artifact.parent / "prediction_2")
        self.assertEqual([path.name for path in first], ["TEST_01.csv", "TEST_02.csv"])
        for first_path, second_path in zip(first, second, strict=True):
            pd.testing.assert_frame_equal(self._assert_submission(first_path), self._assert_submission(second_path))

    def test_flow_train_reload_preserves_mean_meta_feature(self) -> None:
        artifact, manifest = self._fit("flow_stacking")
        model = joblib.load(artifact / manifest["model_file"])
        self.assertEqual(model.meta_mode, "mean")
        self.assertEqual(model.meta_model_.n_features_in_, 1)
        self.assertEqual(set(model.report_["prefix_holdout_rmse"]), {"1", "2"})
        self.assertIn("time_feature", manifest["feature_names"])
        paths = predict(artifact, self.test_dir, self.template_dir, artifact.parent / "prediction")
        self.assertEqual(len(paths), 2)
        for path in paths:
            self._assert_submission(path)

    def test_neighbor_train_reload_writes_retrieval_not_growth_rates(self) -> None:
        artifact, manifest = self._fit("neighbors")
        self.assertIn("spring", manifest["feature_names"])
        self.assertIn("year", manifest["feature_names"])
        paths = predict(artifact, self.test_dir, self.template_dir, artifact.parent / "retrieval")
        self.assertEqual([p.name for p in paths], ["neighbors.csv"])
        result = pd.read_csv(paths[0])
        self.assertEqual(result.columns.tolist(), ["query_case", "rank", "neighbor_case", "inner_product"])
        self.assertEqual(result["query_case"].drop_duplicates().tolist(), ["TEST_01", "TEST_02"])
        self.assertEqual(len(result), 2 * 5)
        self.assertTrue(np.isfinite(result["inner_product"]).all())
        self.assertTrue(set(result["neighbor_case"]) <= set(manifest["training_cases"]))
        report = json.loads((artifact / "metrics.json").read_text())
        self.assertIs(report["predicts_growth_rate"], False)

    def test_existing_artifacts_and_submissions_are_not_overwritten(self) -> None:
        artifact, _ = self._fit("tutorial")
        original_manifest = (artifact / "manifest.json").read_bytes()
        config = make_config("tutorial", {"folds": 2, "model_names": ["ridge"], "best_n": 1})
        with self.assertRaises(FileExistsError):
            train(config, self.input_dir, self.target_dir, artifact)
        self.assertEqual((artifact / "manifest.json").read_bytes(), original_manifest)
        destination = artifact.parent / "prediction"
        output = predict(artifact, self.test_dir, self.template_dir, destination)
        original_csv = output[0].read_bytes()
        with self.assertRaises(FileExistsError):
            predict(artifact, self.test_dir, self.template_dir, destination)
        self.assertEqual(output[0].read_bytes(), original_csv)

    def test_manifest_mismatch_is_rejected_before_output(self) -> None:
        artifact, manifest = self._fit("tutorial")
        manifest["config"]["seed"] += 1
        (artifact / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        destination = artifact.parent / "prediction"
        with self.assertRaisesRegex(ValueError, "configuration do not match"):
            predict(artifact, self.test_dir, self.template_dir, destination)
        self.assertFalse(destination.exists())

    def test_standalone_cli_help_does_not_require_tensorflow(self) -> None:
        project = Path(__file__).resolve().parents[1]
        for script, expected_flag in (("train.py", "--train-input-dir"), ("inference.py", "--artifact-dir")):
            with self.subTest(script=script):
                result = subprocess.run(
                    [sys.executable, str(project / script), "--help"], cwd=self.root,
                    check=False, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(expected_flag, result.stdout)
                self.assertIn("--output-dir", result.stdout)


if __name__ == "__main__":
    unittest.main()
