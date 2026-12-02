"""Exercise case identity, CSV validation, and lossless submission templates."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import PreparedCase, csv_files, load_cases, parse_times, read_csv, write_submissions


class DataTests(unittest.TestCase):
    def _directories(self, root: Path) -> tuple[Path, Path]:
        inputs, targets = root / "inputs", root / "targets"
        inputs.mkdir()
        targets.mkdir()
        return inputs, targets

    def _write_case(self, inputs: Path, targets: Path, name: str, rates: list[object] | None = None) -> None:
        pd.DataFrame({"시간": ["2022-01-01 00:00", "2022-01-02 00:00"], "sensor": [1.0, 2.0]}).to_csv(inputs / f"{name}.csv", index=False)
        pd.DataFrame({"시간": ["2022-01-02", "2022-01-03"], "rate": [0.1, 0.2] if rates is None else rates}).to_csv(targets / f"{name}.csv", index=False)

    def test_pairs_by_exact_stem_in_deterministic_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inputs, targets = self._directories(Path(directory))
            self._write_case(inputs, targets, "CASE_02")
            self._write_case(inputs, targets, "CASE_01")
            (inputs / "ignore.txt").write_text("not csv", encoding="utf-8")
            cases = load_cases(inputs, targets, training=True)
            self.assertEqual([case.case_id for case in cases], ["CASE_01", "CASE_02"])
            self.assertTrue(all(case.training for case in cases))

    def test_unmatched_stems_do_not_silently_zip_by_position(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inputs, targets = self._directories(Path(directory))
            self._write_case(inputs, targets, "CASE_01")
            (targets / "CASE_01.csv").rename(targets / "CASE_02.csv")
            with self.assertRaisesRegex(ValueError, "Case file mismatch"):
                load_cases(inputs, targets, training=True)

    def test_duplicate_stem_and_empty_directory_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "No CSV"):
                csv_files(root)
            with self.assertRaises(FileNotFoundError):
                csv_files(root / "absent")
            (root / "CASE.csv").write_text("x\n1\n", encoding="utf-8")
            (root / "CASE.CSV").write_text("x\n2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate case ID"):
                csv_files(root)

    def test_duplicate_headers_empty_headers_and_header_only_csv_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"
            for content in ("시간,rate,rate\n2022-01-01,1,2\n", "", "시간,rate\n"):
                with self.subTest(content=content):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        read_csv(path)

    def test_timestamp_validation_rejects_duplicates_unsorted_missing_invalid(self) -> None:
        for values in (["2022-01-01", "2022-01-01"], ["2022-01-02", "2022-01-01"], ["2022-01-01", None], ["invalid"]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                parse_times(pd.Series(values), "fixture")

    def test_multiple_targets_on_same_date_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inputs, targets = self._directories(Path(directory))
            self._write_case(inputs, targets, "CASE_01")
            pd.DataFrame({"시간": ["2022-01-02 01:00", "2022-01-02 02:00"], "rate": [0.1, 0.2]}).to_csv(targets / "CASE_01.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Multiple target rows"):
                load_cases(inputs, targets, training=True)

    def test_inference_ignores_placeholder_target_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inputs, targets = self._directories(Path(directory))
            self._write_case(inputs, targets, "TEST_01", ["pending", "unknown"])
            cases = load_cases(inputs, targets, training=False)
            self.assertEqual(cases[0].template["rate"].tolist(), ["pending", "unknown"])
            with self.assertRaises(ValueError):
                load_cases(inputs, targets, training=True)
            template = pd.read_csv(targets / "TEST_01.csv").drop(columns="rate")
            template.to_csv(targets / "TEST_01.csv", index=False)
            self.assertEqual(len(load_cases(inputs, targets, training=False)), 1)
            with self.assertRaisesRegex(ValueError, "needs column 'rate'"):
                load_cases(inputs, targets, training=True)

    def test_training_targets_must_be_finite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inputs, targets = self._directories(Path(directory))
            for rates in ([float("nan"), 1], [float("inf"), 1]):
                self._write_case(inputs, targets, "CASE_01", rates)
                with self.assertRaisesRegex(ValueError, "Nonfinite training targets"):
                    load_cases(inputs, targets, training=True)

    def _prepared(self) -> list[PreparedCase]:
        first = pd.DataFrame({"row_id": [17, 12, 3], "시간": ["2022-01-01", "2022-01-02", "2022-01-03"], "rate": [0, 0, 0], "memo": ["가", "나", "다"]})
        second = pd.DataFrame({"시간": ["2023-03-03"], "rate": [0]})
        return [PreparedCase("TEST_17", np.zeros((3, 1)), None, first), PreparedCase("TEST_02", np.zeros((1, 1)), None, second)]

    def test_submission_keeps_template_columns_row_order_case_lengths_and_rounding(self) -> None:
        cases = self._prepared()
        original = cases[0].template.copy(deep=True)
        predictions = {"TEST_17": np.array([0.123456789, -0.25, 3.0]), "TEST_02": np.array([9.0])}
        with tempfile.TemporaryDirectory() as directory:
            paths = write_submissions(cases, predictions, Path(directory) / "output")
            self.assertEqual([p.name for p in paths], ["TEST_17.csv", "TEST_02.csv"])
            first = pd.read_csv(paths[0])
            self.assertEqual(first.columns.tolist(), original.columns.tolist())
            pd.testing.assert_frame_equal(first.drop(columns="rate"), original.drop(columns="rate"))
            np.testing.assert_allclose(first["rate"], [0.123457, -0.25, 3.0])
            self.assertEqual(len(pd.read_csv(paths[1])), 1)
        pd.testing.assert_frame_equal(cases[0].template, original)

    def test_validation_precedes_any_submission_write(self) -> None:
        cases = self._prepared()
        invalid = [
            {"TEST_17": [1, 2], "TEST_02": [1]},
            {"TEST_17": [1, 2, 3], "TEST_02": [float("nan")]},
            {"TEST_17": [1, 2, 3]},
            {"TEST_17": [1, 2, 3], "TEST_02": [1], "extra": [1]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "output"
            for predictions in invalid:
                with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                    write_submissions(cases, predictions, destination)
                self.assertFalse(destination.exists())

    def test_existing_output_and_duplicate_prepared_ids_are_not_overwritten(self) -> None:
        cases = self._prepared()
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "output"
            destination.mkdir()
            sentinel = destination / "previous.csv"
            sentinel.write_text("original", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_submissions(cases, {"TEST_17": [1, 2, 3], "TEST_02": [1]}, destination)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "original")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                write_submissions([cases[0], cases[0]], {"TEST_17": [1, 2, 3]}, destination)


if __name__ == "__main__":
    unittest.main()
