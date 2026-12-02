"""Integration checks against the supplied baseline cells and persisted CLI."""

from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.artifacts import load_artifacts, save_artifacts
from src.config import TrainingConfig
from src.data import make_submission, read_csv
from src.metrics import nmae
from src.pipeline import TCPipeline, make_scaler


ROOT = Path(__file__).resolve().parents[1]


def baseline_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build deterministic data with two equal maximum targets."""
    rng = np.random.RandomState(19)
    train = pd.DataFrame({
        "ID": [f"{i:04d}" for i in range(26)],
        "number_of_elements": rng.randint(1, 7, 26),
        "mean_atomic_mass": rng.uniform(2, 30, 26),
        "mean_atomic_radius": rng.uniform(1, 5, 26),
        "entropy_fie": rng.uniform(1, 4, 26),
        "critical_temp": rng.uniform(2, 20, 26),
    })
    train.loc[[2, 19], "critical_temp"] = 99.0
    test = train.drop(columns="critical_temp").iloc[:7].copy()
    test["ID"] = [f"T{i:04d}" for i in range(7)]
    return train, test


class PipelineParityTests(unittest.TestCase):
    """Check the complete baseline on one shared small training fixture."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.train, cls.test = baseline_data()
        cls.config = TrainingConfig(variant="baseline", cv=2, n_jobs=1, cv_mode="legacy")
        cls.pipeline = TCPipeline(cls.config).fit(cls.train)

    def test_original_baseline_cells_match_complete_pipeline(self) -> None:
        # Execute only the supplied, reviewed computational cells. Unused GPU
        # definitions, EDA and path-based file IO are deliberately not executed.
        source = (ROOT / "source_reference" / "dacon_TC_actual_code.txt").read_text(encoding="utf-8")
        baseline = source.split("=== NOTEBOOK: baseline.ipynb ===", 1)[1]
        parts = re.split(r"# --- Cell (\d+) ---\n", baseline)
        cells = {int(parts[i]): parts[i + 1] for i in range(1, len(parts), 2)}
        namespace = {
            "train": self.train.copy(), "test": self.test.copy(),
            "np": np, "pd": pd, "seed": 811, "cv": 2,
            "scaler": StandardScaler(), "KFold": KFold,
            "BaggingRegressor": BaggingRegressor,
            "ExtraTreesRegressor": ExtraTreesRegressor,
            "RandomForestRegressor": RandomForestRegressor,
            "KNeighborsRegressor": KNeighborsRegressor,
            "LinearRegression": LinearRegression,
        }
        with contextlib.redirect_stdout(io.StringIO()):
            for number in (1, 4):
                exec(cells[number], namespace)
            # Original final overrides only. Thread count is reduced for tests;
            # all estimator counts, seeds and model hyperparameters stay intact.
            active_models = "knn = KNeighborsRegressor(n_neighbors=10" + cells[6].split("knn = KNeighborsRegressor(n_neighbors=10", 1)[1]
            exec(active_models.replace("n_jobs=-1", "n_jobs=1"), namespace)
            for number in (7, 8, 9, 10, 11):
                exec(cells[number], namespace)
        assert_allclose(self.pipeline.ensemble_.oof_predictions_, namespace["meta_ml_X_train"], rtol=0, atol=0)
        assert_allclose(self.pipeline.predict(self.test), namespace["prediction"], rtol=0, atol=1e-12)
        self.assertEqual(self.pipeline.report_["rows_removed_at_target_max"], 2)
        self.assertEqual(self.pipeline.report_["rows_used"], 24)
        self.assertNotIn("0002", self.pipeline.oof_frame_["ID"].tolist())
        self.assertNotIn("0019", self.pipeline.oof_frame_["ID"].tolist())

    def test_column_order_batching_and_no_input_mutation(self) -> None:
        before = self.test.copy(deep=True)
        expected = self.pipeline.predict(self.test)
        assert_allclose(self.pipeline.predict(self.test.loc[:, self.test.columns[::-1]], batch_size=3), expected, rtol=0, atol=1e-12)
        pd.testing.assert_frame_equal(self.test, before)
        with self.assertRaisesRegex(ValueError, "target column"):
            self.pipeline.predict(self.train)
        with self.assertRaisesRegex(ValueError, "schema mismatch"):
            self.pipeline.predict(self.test.drop(columns="entropy_fie"))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            self.pipeline.predict(self.test, batch_size=0)

    def test_save_load_and_fresh_process_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            train_path, test_path = directory / "train.csv", directory / "test.csv"
            model_dir = directory / "model"
            template_path, output = directory / "sample.csv", directory / "output.csv"
            self.train.to_csv(train_path, index=False)
            self.test.to_csv(test_path, index=False)
            template = pd.DataFrame({"ID": self.test["ID"].iloc[::-1].to_numpy(), "critical_temp": 0.0})
            template.to_csv(template_path, index=False)
            report = save_artifacts(self.pipeline, model_dir, train_csv=train_path)
            restored = load_artifacts(model_dir)
            expected = self.pipeline.predict(self.test)
            assert_allclose(restored.predict(self.test), expected, rtol=0, atol=0)
            self.assertEqual(report["fold_model_count"], 6)
            result = subprocess.run(
                [sys.executable, str(ROOT / "inference.py"), "--model-dir", str(model_dir),
                 "--test-csv", str(test_path), "--sample-submission", str(template_path),
                 "--output", str(output), "--batch-size", "3"],
                cwd=directory, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            submission = read_csv(output)
            self.assertEqual(submission["ID"].tolist(), template["ID"].tolist())
            assert_allclose(submission["critical_temp"].to_numpy(), expected[::-1], rtol=0, atol=1e-12)
            with self.assertRaises(FileExistsError):
                save_artifacts(self.pipeline, model_dir, train_csv=train_path)
            report_file = model_dir / "training_report.json"
            changed_report = json.loads(report_file.read_text())
            changed_report["model_sha256"] = "incorrect"
            report_file.write_text(json.dumps(changed_report))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_artifacts(model_dir)

    def test_constant_target_and_insufficient_rows_fail(self) -> None:
        constant = self.train.assign(critical_temp=5.0)
        with self.assertRaisesRegex(ValueError, "retained 0"):
            TCPipeline(self.config).fit(constant)
        with self.assertRaisesRegex(ValueError, "at least cv"):
            TCPipeline(TrainingConfig(variant="baseline", cv=26, cv_mode="legacy")).fit(self.train)


class ConfigurationAndIOTests(unittest.TestCase):
    def test_original_presets_and_scaler_alias(self) -> None:
        self.assertEqual(TrainingConfig().seed, 42)
        self.assertEqual(TrainingConfig(variant="baseline").seed, 811)
        self.assertEqual(TrainingConfig(seed=9).selection_seed, 42)
        self.assertIsInstance(make_scaler("robust"), MinMaxScaler)
        self.assertIsInstance(make_scaler("standard"), StandardScaler)
        for kwargs in ({"cv": 1}, {"n_jobs": 0}, {"seed": -1}, {"selection_iterations": 0}, {"id_column": "critical_temp"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainingConfig(**kwargs)

    def test_csv_preserves_ids_and_rejects_ambiguous_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            path.write_text("ID,x\n0007,2\n0010,3\n", encoding="utf-8")
            self.assertEqual(read_csv(path)["ID"].tolist(), ["0007", "0010"])
            for text, error in (
                ("ID,x,x\na,1,2\n", "duplicate column"),
                ("ID,x\na,1\na,2\n", "duplicate IDs"),
                ("ID,x\n,1\n", "missing or blank"),
                ("ID,x\na,1,2\n", "field count mismatch"),
                ("ID,x\na\n", "field count mismatch"),
            ):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text), self.assertRaisesRegex(ValueError, error):
                    read_csv(path)

    def test_submission_alignment_and_template_mismatch(self) -> None:
        test = pd.DataFrame({"ID": ["002", "001"], "x": [1, 2]})
        template = pd.DataFrame({"ID": ["001", "002"], "critical_temp": [0, 0], "note": ["a", "b"]})
        result = make_submission(test, np.array([10, 20]), id_column="ID", target_column="critical_temp", template=template)
        self.assertEqual(result["critical_temp"].tolist(), [20, 10])
        self.assertEqual(result.columns.tolist(), template.columns.tolist())
        self.assertEqual(template["critical_temp"].tolist(), [0, 0])
        with self.assertRaisesRegex(ValueError, "match test IDs"):
            make_submission(test, np.array([10, 20]), id_column="ID", target_column="critical_temp", template=template.iloc[:1])

    def test_nmae_definition_and_zero_denominator(self) -> None:
        self.assertEqual(nmae(np.array([1, 3]), np.array([2, 2])), 0.5)
        with self.assertRaisesRegex(ValueError, "undefined"):
            nmae(np.zeros(2), np.ones(2))
        with self.assertRaises(ValueError):
            nmae(np.ones(2), np.ones((2, 1)))


if __name__ == "__main__":
    unittest.main()
