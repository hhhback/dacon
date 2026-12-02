"""Regression checks for malformed input, output atomicity, and numeric ranges."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.config import make_config
from src.data import PreparedCase, RawCase, csv_files, iter_cases, parse_times, read_csv, write_submissions
from src.preprocessing import SensorPreprocessor, TensorScaler


def prepared(case_id="CASE_01", rows=2):
    return PreparedCase(case_id, np.ones((rows, 1)), None,
                        pd.DataFrame({"시간": pd.date_range("2022-01-01", periods=rows), "rate": 0.0}))


class DataHardeningTests(unittest.TestCase):
    def test_numeric_epoch_and_timezone_timestamps_are_not_silently_accepted(self):
        for values in ([1, 2], [1.0, 2.0], ["2022-01-01T00:00:00+09:00"],
                       [pd.Timestamp("2022-01-01", tz="UTC")]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                parse_times(pd.Series(values), "test")
        local = parse_times(pd.Series(["2022-01-01", "2022-01-02 03:00:00"]), "test")
        self.assertEqual(local.iloc[1], pd.Timestamp("2022-01-02 03:00:00"))

    def test_blank_whitespace_and_bom_duplicate_headers_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            for text in (",sensor\n1,2\n", " sensor,sensor\n1,2\n", "\ufeffsensor,sensor\n1,2\n"):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text), self.assertRaisesRegex(ValueError, "header"):
                    read_csv(path, "utf-8")

    def test_casefold_duplicates_and_windows_reserved_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "CASE.csv").write_text("sensor\n1\n")
            (root / "case.csv").write_text("sensor\n1\n")
            with self.assertRaisesRegex(ValueError, "Duplicate case"):
                csv_files(root)
            (root / "case.csv").unlink()
            (root / "CON.csv").write_text("sensor\n1\n")
            with self.assertRaisesRegex(ValueError, "portable"):
                csv_files(root)

    def test_input_rate_column_is_rejected_by_lazy_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, targets = root / "input", root / "targets"
            inputs.mkdir(); targets.mkdir()
            pd.DataFrame({"시간": ["2022-01-01"], "sensor": [1.], "rate": [.1]}).to_csv(inputs / "CASE.csv", index=False)
            pd.DataFrame({"시간": ["2022-01-02"], "rate": [.1]}).to_csv(targets / "CASE.csv", index=False)
            iterator = iter_cases(inputs, targets, training=True)
            with self.assertRaisesRegex(ValueError, "reserved target"):
                next(iterator)

    def test_output_rejects_empty_cases_path_escape_and_wrong_prediction_rank(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = prepared()
            for all_cases, predictions in (([], {}), ([prepared("../escape")], {"../escape": [.1, .2]}),
                                           ([cases], {cases.case_id: np.ones((1, 2))})):
                with self.subTest(cases=all_cases), self.assertRaises(ValueError):
                    write_submissions(all_cases, predictions, root / "output")
            self.assertFalse((root / "output").exists())

    def test_output_accepts_only_vector_or_single_column_and_checks_rounding_overflow(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = prepared()
            result = write_submissions([case], {case.case_id: np.array([[.1], [.2]])}, root / "valid")
            self.assertEqual(len(result), 1)
            with self.assertRaisesRegex(ValueError, "overflow"):
                write_submissions([case], {case.case_id: np.array([1e308, 1e308])}, root / "bad")
            self.assertFalse((root / "bad").exists())

    def test_csv_failure_does_not_commit_a_partial_submission_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "submission"
            destination.mkdir()
            cases = [prepared("CASE_A"), prepared("CASE_B")]
            original = pd.DataFrame.to_csv
            count = 0
            def fail_second(frame, *args, **kwargs):
                nonlocal count
                count += 1
                if count == 2:
                    raise OSError("simulated disk failure")
                return original(frame, *args, **kwargs)
            with patch.object(pd.DataFrame, "to_csv", fail_second), self.assertRaises(OSError):
                write_submissions(cases, {case.case_id: [.1, .2] for case in cases}, destination)
            self.assertTrue(destination.is_dir())
            self.assertEqual(list(destination.iterdir()), [])
            self.assertEqual(list(root.iterdir()), [destination])

    def test_legacy_float32_cast_and_scaler_none_reject_finite_overflow(self):
        cfg = make_config("dl", {"protocol": "legacy", "samples_per_day": 4})
        frame = pd.DataFrame({"시간": pd.date_range("2022-01-01", periods=4, freq="min"), "sensor": 1e40})
        template = pd.DataFrame({"시간": ["2022-01-02"], "rate": [.1]})
        with self.assertRaisesRegex(ValueError, "float32 range"):
            SensorPreprocessor(cfg).fit_transform([RawCase("CASE", frame, template, True)])
        array = np.full((1, 4, 1), 1e40, dtype=np.float64)
        scaler = TensorScaler("none").fit([array])
        with self.assertRaisesRegex(ValueError, "float32 range"):
            scaler.transform(array)


if __name__ == "__main__":
    unittest.main()
