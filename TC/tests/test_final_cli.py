"""Exercise the new default through real subprocesses and persisted artifacts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.artifacts import load_artifacts
from src.config import TrainingConfig
from src.data import read_csv
from src.metrics import nmae, regression_scores
from src.pipeline import TCPipeline
from test_features import make_feature_frame


ROOT = Path(__file__).resolve().parents[1]


class FinalCLITests(unittest.TestCase):
    def run_cli(self, script: str, args: list[str], directory: Path) -> subprocess.CompletedProcess:
        """Start a fresh process with a visible startup hash seed."""
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = "123"
        result = subprocess.run(
            [sys.executable, str(ROOT / script), *args], cwd=directory,
            env=environment, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def test_default_grouped_training_inference_and_repeatability(self) -> None:
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            self.skipTest("FE CLI integration requires LightGBM.")
        frame = make_feature_frame(72).reset_index(drop=True)
        frame.insert(0, "ID", [f"R{i:03d}" for i in range(len(frame))])
        frame.loc[0, "ID"] = "NA"
        frame["group"] = [f"g{i // 6}" for i in range(len(frame))]
        frame["critical_temp"] = 3.0 * frame["mean_atomic_mass"] + frame["mean_Valence"]
        test = frame.iloc[:7].drop(columns=["critical_temp", "group"]).copy()
        test["ID"] = ["NULL", "nan", "0002", "T3", "T4", "T5", "T6"]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            train_csv, test_csv = directory / "train.csv", directory / "test.csv"
            template_csv = directory / "sample.csv"
            frame.to_csv(train_csv, index=False)
            test.to_csv(test_csv, index=False)
            pd.DataFrame({"ID": test["ID"].iloc[::-1].to_numpy(), "critical_temp": 0.0}).to_csv(template_csv, index=False)
            fe_predictions = None
            fe_selections = None
            for run_name, variant in (("baseline", "baseline"), ("fe_first", "feature-engineering"), ("fe_repeat", "feature-engineering")):
                with self.subTest(run=run_name):
                    model_dir = directory / run_name
                    output = directory / f"{run_name}.csv"
                    self.run_cli("train.py", [
                        "--train-csv", str(train_csv), "--output-dir", str(model_dir),
                        "--variant", variant, "--cv", "2", "--group-column", "group",
                        "--selection-iterations", "3", "--selection-top-k", "20",
                    ], directory)
                    self.run_cli("inference.py", [
                        "--model-dir", str(model_dir), "--test-csv", str(test_csv),
                        "--sample-submission", str(template_csv), "--output", str(output),
                        "--batch-size", "3",
                    ], directory)
                    report = json.loads((model_dir / "training_report.json").read_text())
                    selections = json.loads((model_dir / "selected_features.json").read_text())
                    self.assertEqual(report["config"]["cv_mode"], "fold-local")
                    self.assertEqual(report["config"]["n_jobs"], 1)
                    self.assertEqual(report["runtime"]["python_hash_seed"], "123")
                    self.assertEqual(report["rows_used"], len(frame))
                    self.assertEqual(report["splitter"], "GroupKFold")
                    self.assertEqual(selections["scope"], "per-fold")
                    self.assertEqual(len(selections["selected_features_by_fold"]), 2)
                    result = read_csv(output)
                    self.assertEqual(result["ID"].tolist(), test["ID"].iloc[::-1].tolist())
                    restored = load_artifacts(model_dir)
                    self.assertFalse(hasattr(restored, "oof_frame_"))
                    self.assertFalse(hasattr(restored.ensemble_, "oof_predictions_"))
                    self.assertFalse(hasattr(restored.ensemble_, "training_mask_"))
                    expected = restored.predict(read_csv(test_csv))
                    np.testing.assert_allclose(result["critical_temp"], expected[::-1], rtol=0, atol=1e-11)
                    if run_name == "fe_first":
                        fe_predictions = result["critical_temp"].to_numpy()
                        fe_selections = selections
                    elif run_name == "fe_repeat":
                        self.assertEqual(selections, fe_selections)
                        np.testing.assert_array_equal(result["critical_temp"], fe_predictions)

    def test_nested_evaluation_cli_writes_full_coverage_and_manifest(self) -> None:
        frame = make_feature_frame(36).reset_index(drop=True)
        frame.insert(0, "ID", [f"E{i}" for i in range(len(frame))])
        frame["critical_temp"] = frame["mean_atomic_mass"] + frame["mean_Valence"]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory / "train.csv"
            destination = directory / "evaluation"
            frame.to_csv(source, index=False)
            self.run_cli("evaluate.py", [
                "--train-csv", str(source), "--output-dir", str(destination),
                "--variant", "baseline", "--outer-cv", "2", "--cv", "2",
            ], directory)
            report = json.loads((destination / "evaluation_report.json").read_text())
            predicted = read_csv(destination / "outer_predictions.csv")
            self.assertEqual(report["rows_evaluated"], len(frame))
            self.assertEqual(predicted["ID"].tolist(), frame["ID"].tolist())
            self.assertEqual(set(predicted[report["fold_column"]]), {1, 2})
            self.assertTrue((destination / "manifest.json").is_file())
            self.assertFalse((destination / "model.joblib").exists())
            expected = regression_scores(predicted["critical_temp"], predicted[report["prediction_column"]])
            self.assertAlmostEqual(report["metrics"]["nmae"], expected["nmae"])


class FinalEdgeTests(unittest.TestCase):
    def test_metric_extreme_finite_values_and_complex_rejection(self) -> None:
        values = np.full(10, 1e308)
        self.assertEqual(nmae(values, np.zeros(10)), 1.0)
        self.assertEqual(regression_scores(values, values), {"mae": 0.0, "nmae": 0.0})
        nearby = np.nextafter(values, np.inf)
        residual = float(nearby[0] - values[0])
        self.assertEqual(regression_scores(values, nearby), {"mae": residual, "nmae": residual / 1e308})
        self.assertEqual(regression_scores(np.zeros(2), np.ones(2)), {"mae": 1.0, "nmae": None})
        with self.assertRaisesRegex(ValueError, "float64"):
            regression_scores(np.array([1e308]), np.array([-1e308]))
        with self.assertRaisesRegex(ValueError, "complex"):
            regression_scores(np.array([1 + 1j]), np.ones(1))

    def test_new_defaults_and_invalid_group_configuration(self) -> None:
        self.assertEqual(TrainingConfig().cv_mode, "fold-local")
        self.assertEqual(TrainingConfig().n_jobs, 1)
        for kwargs in (
            {"group_column": "ID"}, {"group_column": "critical_temp"},
            {"group_column": "group", "cv_mode": "legacy"},
            {"filter_max_target": 1}, {"cv_mode": "unknown"}, {"target_column": []},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainingConfig(**kwargs)

    def test_pipeline_failed_refit_invalidates_previous_model(self) -> None:
        from unittest.mock import patch
        from sklearn.tree import DecisionTreeRegressor

        frame = make_feature_frame(12).reset_index(drop=True)
        frame.insert(0, "ID", [str(i) for i in range(len(frame))])
        frame["critical_temp"] = np.arange(len(frame), dtype=float)
        config = TrainingConfig(variant="baseline", cv=2, filter_max_target=False)
        models = [(name, DecisionTreeRegressor(max_depth=1, random_state=1)) for name in ("a", "b", "c")]
        with patch("src.fold_model.make_base_estimators", return_value=models):
            fitted = TCPipeline(config).fit(frame)
        with self.assertRaises(ValueError):
            fitted.fit(frame.assign(critical_temp=np.nan))
        with self.assertRaisesRegex(RuntimeError, "fitted"):
            fitted.predict(frame.drop(columns="critical_temp"))


if __name__ == "__main__":
    unittest.main()
