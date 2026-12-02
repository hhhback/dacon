"""Run both public CLIs and compare the FE path with original notebook cells."""

from __future__ import annotations

import contextlib
import io
import re
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from src.artifacts import load_artifacts
from src.data import read_csv
from test_features import make_feature_frame


ROOT = Path(__file__).resolve().parents[1]


class CommandLineTests(unittest.TestCase):
    def test_both_train_inference_clis_and_literal_fe_parity(self) -> None:
        """Reduce only folds/selection repetitions/workers for a fast full run."""
        try:
            from lightgbm import LGBMRegressor
        except ImportError:
            self.skipTest("Full FE CLI integration requires LightGBM.")
        features = make_feature_frame(rows=107).reset_index(drop=True)
        frame = features.copy()
        frame.insert(0, "ID", [f"{i:04d}" for i in range(len(frame))])
        target = 5 * frame["mean_atomic_mass"] + 2 * frame["mean_Valence"]
        train = frame.iloc[:100].copy()
        train["critical_temp"] = target.iloc[:100]
        test = frame.iloc[100:].copy()

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            train_path, test_path = directory / "train.csv", directory / "test.csv"
            train.to_csv(train_path, index=False)
            test.to_csv(test_path, index=False)
            for variant in ("baseline", "feature-engineering"):
                with self.subTest(variant=variant):
                    model_dir, output = directory / variant, directory / f"{variant}.csv"
                    fitted = subprocess.run(
                        [sys.executable, str(ROOT / "train.py"), "--train-csv", str(train_path),
                         "--output-dir", str(model_dir), "--variant", variant, "--cv-mode", "legacy", "--cv", "2",
                         "--selection-iterations", "3", "--n-jobs", "1"],
                        cwd=directory, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(fitted.returncode, 0, fitted.stderr)
                    predicted = subprocess.run(
                        [sys.executable, str(ROOT / "inference.py"), "--model-dir", str(model_dir),
                         "--test-csv", str(test_path), "--output", str(output)],
                        cwd=directory, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(predicted.returncode, 0, predicted.stderr)
                    actual = read_csv(output)
                    self.assertEqual(actual["ID"].tolist(), test["ID"].tolist())
                    pipeline = load_artifacts(model_dir)
                    self.assertEqual(pipeline.report_["fold_model_count"], 6)
                    self.assertEqual(pipeline.config.seed, 811 if variant == "baseline" else 42)
                    if variant == "baseline":
                        continue

                    # Reference uses the same CSV-parsed values as train.py;
                    # this avoids unrelated CSV roundtrip rounding differences.
                    reference = {
                        "train": read_csv(train_path), "test": read_csv(test_path),
                        "np": np, "pd": pd, "seed": 42, "cv": 2,
                        "scaler": StandardScaler(), "KFold": KFold,
                        "BaggingRegressor": BaggingRegressor,
                        "ExtraTreesRegressor": ExtraTreesRegressor,
                        "RandomForestRegressor": RandomForestRegressor,
                        "KNeighborsRegressor": KNeighborsRegressor,
                        "LinearRegression": LinearRegression,
                        "LGBMRegressor": LGBMRegressor,
                        "trange": lambda original_iterations: range(3),
                    }
                    source = (ROOT / "source_reference" / "dacon_TC_actual_code.txt").read_text(encoding="utf-8")
                    source = source.split("=== NOTEBOOK: baseline.ipynb ===", 1)[0]
                    parts = re.split(r"# --- Cell (\d+) ---\n", source)
                    cells = {int(parts[i]): parts[i + 1] for i in range(1, len(parts), 2)}
                    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                        warnings.simplefilter("ignore", FutureWarning)
                        for number in (6, 8, 10, 12, 14, 16, 17, 21, 22, 24, 25, 26, 28):
                            exec(cells[number].replace("n_jobs=-1", "n_jobs=1"), reference)
                    self.assertEqual(pipeline.selected_features_, reference["select_columns"])
                    # v2 keeps fit-only arrays in CSV, not in the inference binary.
                    oof = read_csv(model_dir / "oof_predictions.csv")
                    columns = [pipeline.report_["oof_columns"][name] for name in pipeline.ensemble_.estimator_names_]
                    assert_allclose(oof.loc[:, columns].to_numpy(), reference["meta_ml_X_train"], rtol=0, atol=1e-10)
                    assert_allclose(actual["critical_temp"], reference["prediction"], rtol=0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
