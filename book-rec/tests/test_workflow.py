"""Check data semantics that can change accidentally during notebook extraction."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from book_rec.analysis import build_report
from book_rec.io import check_output_paths, write_outputs
from book_rec.preprocess import prepare_data


class WorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.train = pd.DataFrame({
            "User-ID": [1, 2], "Book-ID": ["A", "B"], "Book-Rating": [8, 0],
            "Location": ["Seoul", None], "Age": [30.0, np.nan], "feature": [1, 2],
        })
        self.test = pd.DataFrame({
            "User-ID": [1], "Book-ID": ["C"], "Location": ["Busan"],
            "Age": [20.0], "feature": [3], "extra_test": [99], "Book-Rating": [10],
        })

    def test_exact_notebook_concat_without_mutating_inputs(self) -> None:
        train_before, test_before = self.train.copy(), self.test.copy()
        expected_train, expected_test = self.train.copy(), self.test.copy()
        expected_train["data_src"] = "train"
        expected_test["Book-Rating"] = -9
        expected_test["data_src"] = "test"
        expected = pd.concat([expected_train[expected_train.columns], expected_test[expected_train.columns]], axis=0)
        prepared = prepare_data(self.train, self.test)
        assert_frame_equal(prepared.total, expected)
        assert_frame_equal(self.train, train_before)
        assert_frame_equal(self.test, test_before)
        self.assertEqual(prepared.total.index.tolist(), [0, 1, 0])
        self.assertEqual(prepared.dropped_test_columns, ("extra_test",))

    def test_report_uses_marked_shapes_and_notebook_statistics(self) -> None:
        prepared = prepare_data(self.train, self.test)
        report = build_report(prepared)
        self.assertEqual(report["train_shape"], [2, 7])
        self.assertEqual(report["test_shape"], [1, 8])
        self.assertEqual(report["unique_counts"], {"User-ID": 2, "Book-ID": 3, "Location": 2})
        self.assertEqual(report["null_counts"]["Age"], 1)
        self.assertEqual(report["age_describe"], prepared.total["Age"].describe().round(2).to_dict())
        json.dumps(report, allow_nan=False)

    def test_all_missing_age_becomes_strict_json_null(self) -> None:
        self.train["Age"] = np.nan
        self.test["Age"] = np.nan
        report = build_report(prepare_data(self.train, self.test))
        self.assertEqual(report["age_describe"]["count"], 0.0)
        self.assertIsNone(report["age_describe"]["mean"])
        json.dumps(report, allow_nan=False)

    def test_existing_source_markers_are_replaced_without_mutating_inputs(self) -> None:
        self.train["data_src"] = "old-train"
        self.test["data_src"] = "old-test"
        train_before, test_before = self.train.copy(), self.test.copy()
        prepared = prepare_data(self.train, self.test)
        self.assertEqual(prepared.total["data_src"].tolist(), ["train", "train", "test"])
        assert_frame_equal(self.train, train_before)
        assert_frame_equal(self.test, test_before)

    def test_empty_sources_keep_schema_and_zero_count(self) -> None:
        prepared = prepare_data(self.train.iloc[:0], self.test.iloc[:0])
        report = build_report(prepared)
        self.assertEqual(prepared.total.shape, (0, 7))
        self.assertEqual(report["unique_counts"], {"User-ID": 0, "Book-ID": 0, "Location": 0})
        self.assertEqual(report["age_describe"]["count"], 0)
        self.assertEqual(report["null_counts"]["Age"], 0)
        json.dumps(report, allow_nan=False)

    def test_categorical_age_keeps_describe_semantics(self) -> None:
        self.train["Age"] = ["adult", "child"]
        self.test["Age"] = ["adult"]
        prepared = prepare_data(self.train, self.test)
        self.assertEqual(
            build_report(prepared)["age_describe"],
            prepared.total["Age"].describe().round(2).to_dict(),
        )

    def test_infinite_age_statistics_are_explicit_json_strings(self) -> None:
        self.train["Age"] = [float("inf"), 30.0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            report = build_report(prepare_data(self.train, self.test))
        self.assertEqual(report["age_describe"]["max"], "Infinity")
        self.assertEqual(report["age_describe"]["mean"], "Infinity")
        self.assertIsNone(report["age_describe"]["std"])
        json.dumps(report, allow_nan=False)

    def test_duplicated_dataframe_column_is_rejected(self) -> None:
        broken = pd.concat([self.train, self.train[["Age"]]], axis=1)
        with self.assertRaisesRegex(ValueError, "duplicate column names"):
            prepare_data(broken, self.test)

    def test_missing_training_feature_in_test_is_explicit(self) -> None:
        with self.assertRaisesRegex(ValueError, "test is missing required columns: feature"):
            prepare_data(self.train, self.test.drop(columns="feature"))

    def test_output_cannot_replace_input_even_with_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            with self.assertRaisesRegex(ValueError, "overwrite an input"):
                check_output_paths([path], [path, Path(directory) / "report.json"], True)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow") is not None, "pyarrow is not installed")
    def test_parquet_roundtrip_keeps_index_and_values(self) -> None:
        prepared = prepare_data(self.train, self.test)
        report = build_report(prepared)
        with tempfile.TemporaryDirectory() as directory:
            parquet = Path(directory) / "total.parquet"
            report_path = Path(directory) / "report.json"
            write_outputs(prepared.total, report, parquet, report_path)
            assert_frame_equal(pd.read_parquet(parquet), prepared.total)
            self.assertEqual(json.loads(report_path.read_text(encoding="utf-8")), report)


if __name__ == "__main__":
    unittest.main()
