"""Exercise malformed inputs and output failures that can corrupt an EDA run."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from book_rec.io import (
    OutputCommitError,
    check_output_paths,
    input_metadata,
    read_csv,
    verify_input_unchanged,
    write_outputs,
)


class CSVTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "input.csv"

    def test_duplicate_and_blank_headers_are_rejected_before_mangling(self) -> None:
        for text, message in [
            ("a,a\n1,2\n", "duplicate header"),
            ("\ufeffa,a\n1,2\n", "duplicate header"),
            ("a,,c\n1,2,3\n", "empty header"),
            ('a," ",c\n1,2,3\n', "empty header"),
        ]:
            with self.subTest(text=text):
                self.path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    read_csv(self.path)

    def test_empty_files_fail_but_header_only_and_short_rows_keep_pandas_behavior(self) -> None:
        for text in ("", "  \n\n"):
            self.path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no header"):
                read_csv(self.path)
        self.path.write_text("a,b\n", encoding="utf-8")
        self.assertEqual(read_csv(self.path).shape, (0, 2))
        self.path.write_text("a,b\n1\n", encoding="utf-8")
        self.assertTrue(pd.isna(read_csv(self.path).iloc[0]["b"]))

    def test_surplus_fields_and_broken_quotes_fail_without_implicit_index(self) -> None:
        for text in ("a,b\n0,1,2\n1,3,4\n", 'a,b\n1,"unclosed\n'):
            self.path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Cannot parse CSV"):
                read_csv(self.path)

    def test_default_inference_and_optional_string_ids_are_distinct(self) -> None:
        self.path.write_text("User-ID,Book-ID,Age\n001,0007,young\n002,NA,old\n", encoding="utf-8")
        inferred = read_csv(self.path)
        strings = read_csv(self.path, id_dtype="string")
        self.assertEqual(inferred["User-ID"].tolist(), [1, 2])
        self.assertEqual(strings["User-ID"].tolist(), ["001", "002"])
        self.assertEqual(strings["Book-ID"].iloc[0], "0007")
        self.assertTrue(pd.isna(strings["Book-ID"].iloc[1]))
        self.assertEqual(strings["Age"].tolist(), ["young", "old"])

    def test_invalid_encoding_and_missing_file_have_context(self) -> None:
        self.path.write_text("a,b\n1,2\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Cannot decode CSV"):
            read_csv(self.path, encoding="unknown-encoding-123")
        with self.assertRaisesRegex(FileNotFoundError, "CSV file not found"):
            read_csv(self.path.parent / "missing.csv")

    def test_hash_and_input_change_detection(self) -> None:
        payload = b"a,b\n1,2\n"
        self.path.write_bytes(payload)
        metadata = input_metadata(self.path, hash_input=True)
        self.assertEqual(metadata["sha256"], hashlib.sha256(payload).hexdigest())
        self.assertIsNone(input_metadata(self.path)["sha256"])
        verify_input_unchanged(self.path, metadata)
        self.path.write_bytes(payload + b"3,4\n")
        with self.assertRaisesRegex(ValueError, "changed during this run"):
            verify_input_unchanged(self.path, metadata)


class PathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source.csv"
        self.source.write_text("a\n1\n", encoding="utf-8")

    def test_tilde_and_normalized_input_aliases_are_protected(self) -> None:
        with self.assertRaisesRegex(ValueError, "overwrite an input"):
            check_output_paths([self.source], [self.root / "folder" / ".." / "source.csv"], True)
        with self.assertRaisesRegex(ValueError, "overwrite an input"):
            check_output_paths([Path.home() / "book-input.csv"], [Path("~/book-input.csv")], True)

    def test_hardlinked_input_or_output_paths_are_rejected(self) -> None:
        alias = self.root / "alias.csv"
        try:
            os.link(self.source, alias)
        except OSError as error:
            self.skipTest(f"File system does not support hard links: {error}")
        with self.assertRaisesRegex(ValueError, "overwrite an input"):
            check_output_paths([self.source], [alias], True)
        with self.assertRaisesRegex(ValueError, "same file"):
            check_output_paths([self.source, alias], [self.root / "output"], False)
        with self.assertRaisesRegex(ValueError, "different files"):
            check_output_paths([], [self.source, alias], True)

    def test_symlink_outputs_are_refused_even_when_broken(self) -> None:
        link = self.root / "link.csv"
        try:
            link.symlink_to(self.source)
        except OSError as error:
            self.skipTest(f"Symlinks are unavailable: {error}")
        with self.assertRaisesRegex(ValueError, "overwrite an input"):
            check_output_paths([self.source], [link], True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            check_output_paths([], [link], True)
        self.source.unlink()
        with self.assertRaisesRegex(ValueError, "symlink"):
            check_output_paths([], [link], True)

    def test_directory_nested_and_file_parent_outputs_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a regular file"):
            check_output_paths([], [self.root], True)
        with self.assertRaisesRegex(ValueError, "parent directory of another"):
            check_output_paths([], [self.root / "out", self.root / "out" / "report.json"], False)
        with self.assertRaisesRegex(ValueError, "parent is not a directory"):
            check_output_paths([], [self.source / "report.json"], False)


@unittest.skipUnless(importlib.util.find_spec("pyarrow") is not None, "pyarrow is not installed")
class OutputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.parquet = self.root / "total.parquet"
        self.report = self.root / "report.json"
        self.total = pd.DataFrame({"value": [1, 2]}, index=[0, 0])

    def assert_no_temporary_files(self) -> None:
        self.assertEqual(list(self.root.glob(".*.tmp")), [])

    def test_existing_outputs_require_overwrite_and_remain_intact_on_error(self) -> None:
        self.parquet.write_bytes(b"old parquet")
        self.report.write_text("old report", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            write_outputs(self.total, {}, self.parquet, self.report)
        self.assertEqual(self.parquet.read_bytes(), b"old parquet")
        self.assertEqual(self.report.read_text(encoding="utf-8"), "old report")
        write_outputs(self.total, {"ok": True}, self.parquet, self.report, overwrite=True)
        pd.testing.assert_frame_equal(pd.read_parquet(self.parquet), self.total)
        self.assertEqual(json.loads(self.report.read_text(encoding="utf-8")), {"ok": True})
        self.assert_no_temporary_files()

    def test_json_serialization_failure_creates_no_outputs(self) -> None:
        with self.assertRaises(ValueError):
            write_outputs(self.total, {"invalid": float("nan")}, self.parquet, self.report)
        self.assertFalse(self.parquet.exists())
        self.assertFalse(self.report.exists())
        self.assert_no_temporary_files()

    def test_parquet_serialization_failure_cleans_staging_and_preserves_previous_files(self) -> None:
        self.parquet.write_bytes(b"old parquet")
        self.report.write_text("old report", encoding="utf-8")
        incompatible = pd.DataFrame({"User-ID": [123, "ABC"]})
        with self.assertRaisesRegex(ValueError, "id-dtype string"):
            write_outputs(incompatible, {}, self.parquet, self.report, overwrite=True)
        self.assertEqual(self.parquet.read_bytes(), b"old parquet")
        self.assertEqual(self.report.read_text(encoding="utf-8"), "old report")
        self.assert_no_temporary_files()

    def test_second_commit_failure_reports_partial_result_and_cleans_staging(self) -> None:
        self.parquet.write_bytes(b"old parquet")
        self.report.write_text("old report", encoding="utf-8")
        original_replace = os.replace

        def fail_report(source: Path, destination: Path) -> None:
            if Path(destination) == self.report:
                raise PermissionError("simulated report destination failure")
            original_replace(source, destination)

        with patch("book_rec.io.os.replace", side_effect=fail_report):
            with self.assertRaisesRegex(OutputCommitError, "Partial output commit"):
                write_outputs(self.total, {}, self.parquet, self.report, overwrite=True)
        pd.testing.assert_frame_equal(pd.read_parquet(self.parquet), self.total)
        self.assertEqual(self.report.read_text(encoding="utf-8"), "old report")
        self.assert_no_temporary_files()

    def test_racing_new_report_is_not_clobbered_without_overwrite(self) -> None:
        original_link = os.link

        def create_report_after_parquet(source: Path, destination: Path) -> None:
            original_link(source, destination)
            if Path(destination) == self.parquet:
                self.report.write_text("created by another process", encoding="utf-8")

        with patch("book_rec.io.os.link", side_effect=create_report_after_parquet):
            with self.assertRaises(OutputCommitError):
                write_outputs(self.total, {}, self.parquet, self.report)
        self.assertEqual(self.report.read_text(encoding="utf-8"), "created by another process")
        self.assert_no_temporary_files()
