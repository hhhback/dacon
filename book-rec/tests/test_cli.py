"""Verify the public CLI from a directory outside the project."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "analyze.py"


@unittest.skipUnless(importlib.util.find_spec("pyarrow") is not None, "pyarrow is not installed")
class CLITests(unittest.TestCase):
    def test_cli_string_ids_hashes_report_and_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, test = root / "train data.csv", root / "test data.csv"
            train.write_text(
                "User-ID,Book-ID,Book-Rating,Location,Age\n001,0002,8,Seoul,30\n",
                encoding="utf-8",
            )
            test.write_text("Book-ID,User-ID,Location,Age,extra\nA03,002,Busan,,9\n", encoding="utf-8")
            parquet, report = root / "output" / "total.parquet", root / "output" / "report.json"
            command = [
                sys.executable, str(SCRIPT), "--train-csv", str(train), "--test-csv", str(test),
                "--output-parquet", str(parquet), "--report-json", str(report),
                "--id-dtype", "string", "--hash-inputs",
            ]
            result = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            recorded = json.loads(result.stdout)
            self.assertEqual(recorded, json.loads(report.read_text(encoding="utf-8")))
            self.assertEqual(recorded["input_files"]["train"]["sha256"], hashlib.sha256(train.read_bytes()).hexdigest())
            self.assertEqual(recorded["preparation"]["dropped_test_columns"], ["extra"])
            self.assertEqual(recorded["reproducibility"]["options"]["id_dtype"], "string")
            self.assertIn("pandas", recorded["reproducibility"]["versions"])
            actual = pd.read_parquet(parquet)
            self.assertEqual(actual["User-ID"].tolist(), ["001", "002"])
            self.assertEqual(actual["Book-ID"].tolist(), ["0002", "A03"])
            self.assertEqual(actual["Book-Rating"].tolist(), [8, -9])
            self.assertEqual(actual.index.tolist(), [0, 0])
            # Repeating the same run cannot silently overwrite previous results.
            again = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
            self.assertEqual(again.returncode, 2)
            self.assertIn("--overwrite", again.stderr)

    def test_cli_schema_failure_does_not_create_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, test = root / "train.csv", root / "test.csv"
            train.write_text("User-ID,Book-ID,Book-Rating,Location,Age\n1,A,8,Seoul,30\n", encoding="utf-8")
            test.write_text("User-ID,Book-ID,Location\n2,B,Busan\n", encoding="utf-8")
            parquet, report = root / "total.parquet", root / "report.json"
            result = subprocess.run([
                sys.executable, str(SCRIPT), "--train-csv", str(train), "--test-csv", str(test),
                "--output-parquet", str(parquet), "--report-json", str(report),
            ], cwd=root, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn("test is missing required columns: Age", result.stderr)
            self.assertFalse(parquet.exists())
            self.assertFalse(report.exists())
