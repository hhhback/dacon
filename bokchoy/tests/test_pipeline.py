"""Synthetic-data CLI integration tests; scores are not competition results.

These tests create their own temporary CSVs and perform one training epoch.
They require TensorFlow, but never download data, pretrained weights or models.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.preprocessing import FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _fixture(directory: Path, samples_per_day: int = 32) -> dict[str, Path]:
    """Write all 38 canonical columns and variable-length case templates."""
    folders = {name: directory / name for name in ("train_input", "train_target", "test_input", "templates")}
    for folder in folders.values():
        folder.mkdir(parents=True)
    specifications = [
        ("CASE_01", 5, True), ("CASE_02", 6, True), ("CASE_03", 5, True),
        ("TEST_01", 5, False), ("TEST_02", 6, False),
    ]
    integer_columns = {"펌프상태", "냉방상태", "외부환기팬상태", "카메라상태"}
    for case_number, (case_id, day_count, training) in enumerate(specifications):
        start = pd.Timestamp("2024-04-01") + pd.Timedelta(days=case_number * 10)
        times = pd.DatetimeIndex([
            day + pd.Timedelta(minutes=minute)
            for day in pd.date_range(start, periods=day_count, freq="D")
            for minute in range(samples_per_day)
        ])
        day_number = np.repeat(np.arange(day_count), samples_per_day)
        minute_number = np.tile(np.arange(samples_per_day), day_count)
        data: dict[str, object] = {"시간": times.strftime("%Y-%m-%d %H:%M:%S")}
        for column_number, column in enumerate(FEATURE_COLUMNS[1:], start=1):
            if column in integer_columns:
                data[column] = ((minute_number + column_number) % 2).astype(int)
            else:
                data[column] = (
                    case_number * 0.1 + column_number * 0.03 + day_number * 0.05
                    + minute_number * 0.002 + np.sin(minute_number / 5 + column_number) * 0.01
                )
        frame = pd.DataFrame(data)[FEATURE_COLUMNS]
        dates = pd.date_range(start + pd.Timedelta(days=1), periods=day_count, freq="D")
        template = pd.DataFrame({
            "시간": dates.strftime("%Y-%m-%d"),
            "rate": 0.05 + np.arange(day_count) * 0.02 + case_number * 0.01 if training else ["not-a-label"] * day_count,
            "row_note": [f"keep-{case_id}-{i}" for i in range(day_count)],
        })
        input_folder = folders["train_input"] if training else folders["test_input"]
        template_folder = folders["train_target"] if training else folders["templates"]
        frame.to_csv(input_folder / f"{case_id}.csv", index=False, encoding="utf-8-sig")
        template.to_csv(template_folder / f"{case_id}.csv", index=False, encoding="utf-8-sig")
    return folders


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is not installed")
class DeepCliPipelineTests(unittest.TestCase):
    """Run training and inference in independent Python processes."""

    def _run_cli(self, script: str, *arguments: object) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        environment.update({
            "TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "2",
            "PYTHONHASHSEED": "1011",
        })
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / script), *(str(value) for value in arguments)],
            cwd=PROJECT_ROOT, env=environment, text=True, encoding="utf-8",
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300,
        )
        self.assertEqual(result.returncode, 0, f"{script} failed:\n{result.stdout}")
        return result

    def _exercise_deep_experiment(self, experiment: str) -> None:
        with tempfile.TemporaryDirectory(prefix=f"bokchoy-{experiment}-") as temporary:
            directory = Path(temporary)
            data = _fixture(directory)
            artifact = directory / "artifact"
            self._run_cli(
                "train.py", "--protocol", "legacy", "--experiment", experiment,
                "--train-input-dir", data["train_input"], "--train-target-dir", data["train_target"],
                "--output-dir", artifact, "--samples-per-day", 32, "--validation-cases", 1,
                "--epochs", 1, "--batch-size", 4,
            )
            manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["training_rows"], 16)
            self.assertEqual(manifest["training_cases"], ["CASE_01", "CASE_02", "CASE_03"])
            self.assertEqual(len(manifest["feature_names"]), 29)
            self.assertEqual(manifest["config"]["target_transform"], "log1p")
            self.assertEqual(manifest["config"]["window_layout"], "notebook")
            expected_shape = [32, 29, 5] if experiment == "sliding" else [32, 29]
            self.assertEqual([fold["id"] for fold in manifest["folds"]], [0, 1, 2])
            for fold in manifest["folds"]:
                self.assertEqual(fold["input_shape"], expected_shape)
                self.assertTrue((artifact / fold["weights"]).is_file())
                self.assertTrue((artifact / fold["scaler"]).is_file())
            metrics = json.loads((artifact / "metrics.json").read_text(encoding="utf-8"))
            self.assertTrue(np.isfinite(metrics["oof_rmse_rate"]))
            self.assertTrue(all(fold["epochs_ran"] == 1 for fold in metrics["folds"]))

            outputs = {}
            for selection in (None, 0, 1, 2):
                output = directory / ("all_folds" if selection is None else f"fold_{selection}")
                arguments = [
                    "--artifact-dir", artifact, "--test-input-dir", data["test_input"],
                    "--template-dir", data["templates"], "--output-dir", output,
                    "--batch-size", 4,
                ]
                if selection is not None:
                    arguments += ["--folds", selection]
                self._run_cli("inference.py", *arguments)
                outputs[selection] = output

            for case_id, rows in (("TEST_01", 5), ("TEST_02", 6)):
                original = pd.read_csv(data["templates"] / f"{case_id}.csv")
                actual = pd.read_csv(outputs[None] / f"{case_id}.csv")
                self.assertEqual(len(actual), rows)
                self.assertEqual(actual.columns.tolist(), original.columns.tolist())
                pd.testing.assert_series_equal(actual["시간"], original["시간"])
                pd.testing.assert_series_equal(actual["row_note"], original["row_note"])
                self.assertTrue(np.isfinite(actual["rate"]).all())
                individually_restored = [
                    pd.read_csv(outputs[fold] / f"{case_id}.csv")["rate"].to_numpy()
                    for fold in (0, 1, 2)
                ]
                expected = np.mean(individually_restored, axis=0)
                np.testing.assert_allclose(actual["rate"].to_numpy(), expected, rtol=1e-6, atol=1e-7)

    def test_dl_cli_round_trip_and_original_scale_fold_mean(self) -> None:
        self._exercise_deep_experiment("dl")

    def test_sliding_cli_round_trip_and_original_scale_fold_mean(self) -> None:
        self._exercise_deep_experiment("sliding")


if __name__ == "__main__":
    unittest.main()
