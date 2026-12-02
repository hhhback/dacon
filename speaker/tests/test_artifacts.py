"""Offline regressions for artifact integrity, strict input and submission IDs."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.io_utils import (
    ensure_new_output_dir,
    ensure_output_file,
    read_input_csv,
    read_json,
    read_row_identity,
    write_json,
)


class StrictInputTests(unittest.TestCase):
    """Reject ambiguities before pandas or JSON can silently normalize them."""

    def test_duplicate_or_blank_csv_headers_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.csv"
            for content in ("ID,ID\na,b\n", ",Target\na,joy\n", "ID, \na,joy\n"):
                path.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(ValueError):
                    read_input_csv(path)

    def test_wrong_csv_row_width_and_missing_files_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.csv"
            with self.assertRaises(ValueError):
                read_input_csv(path)
            for content in ("ID,Target\na\n", "ID,Target\na,joy,extra\n", ""):
                path.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(ValueError):
                    read_input_csv(path)

    def test_nonfinite_or_duplicate_json_keys_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.json"
            for content in ('{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}', '{"seed":1,"seed":2}'):
                path.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(ValueError):
                    read_json(path)

    def test_identity_preserves_literal_na_and_leading_zeros(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "identity.csv"
            path.write_text("ID,Target\n001,joy\nNA,anger\n한글,sadness\n", encoding="utf-8-sig")
            self.assertEqual(
                read_row_identity(path),
                {"count": 3, "id_column": "ID", "ids": ["001", "NA", "한글"]},
            )

    def test_long_utterance_has_no_hidden_csv_reader_128k_limit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "long.csv"
            utterance = "x" * 140_000
            path.write_text("Utterance,Speaker,Dialogue_ID\n" + utterance + ",A,1\n", encoding="utf-8")
            result = read_input_csv(path)
            self.assertEqual(result.loc[0, "Utterance"], utterance)

    def test_empty_or_duplicate_identity_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad_ids.csv"
            for content in (
                "ID,Target\n,joy\n2,anger\n",
                "ID,Target\n   ,joy\n2,anger\n",
                "ID,Target\n001,joy\n001,anger\n",
            ):
                path.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(ValueError):
                    read_row_identity(path)

    def test_output_guards_leave_existing_input_bytes_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "train.csv"
            original = b"a,b\n1,2\n"
            source.write_bytes(original)
            with self.assertRaises(ValueError):
                ensure_output_file(source, input_paths=(source,))
            with self.assertRaises(ValueError):
                ensure_new_output_dir(root, input_paths=(source,))
            self.assertEqual(source.read_bytes(), original)


class ManifestTests(unittest.TestCase):
    """Verify bytes first, then independently verify preprocessing relationships."""

    @staticmethod
    def prepare(root: Path) -> Path:
        """Build the actual v2 output contract through the offline CLI code."""
        import preprocess

        raw = root / "source.csv"
        pd.DataFrame(
            {
                "Utterance": [f"row {index}" for index in range(32)],
                "Speaker": ["A", "B"] * 16,
                "Dialogue_ID": [index // 2 for index in range(32)],
                "Target": ["joy", "anger"] * 16,
            }
        ).to_csv(raw, index=False)
        output = root / "prepared"
        with contextlib.redirect_stdout(io.StringIO()):
            status = preprocess.main([
                "--train-csv", str(raw), "--output-dir", str(output),
                "--sep-token", "</s>", "--validation-size", "0.25", "--seed", "1011",
            ])
        if status != 0:
            raise AssertionError(f"Unexpected preprocessing status: {status}")
        return output

    def test_valid_prepared_manifest_and_group_audit(self) -> None:
        from src.artifacts import validate_preprocessed, verify_manifest

        with tempfile.TemporaryDirectory() as temporary:
            output = self.prepare(Path(temporary))
            manifest = verify_manifest(output, "preprocessed")
            bundle = validate_preprocessed(output)
            self.assertEqual(manifest["artifact_kind"], "preprocessed")
            self.assertEqual(bundle["config"]["schema_version"], 2)
            self.assertEqual(bundle["config"]["split_strategy"], "group")
            groups, indices = bundle["groups"], bundle["indices"]
            self.assertFalse(
                {groups[index] for index in indices["train"]}
                & {groups[index] for index in indices["validation"]}
            )

    def test_reordered_class_mapping_cannot_pass_saved_hash(self) -> None:
        from src.artifacts import verify_manifest

        with tempfile.TemporaryDirectory() as temporary:
            output = self.prepare(Path(temporary))
            document = read_json(output / "labels.json")
            document["classes"].reverse()
            write_json(output / "labels.json", document)
            with self.assertRaises(ValueError):
                verify_manifest(output, "preprocessed")

    def test_missing_file_or_wrong_artifact_kind_is_rejected(self) -> None:
        from src.artifacts import verify_manifest

        with tempfile.TemporaryDirectory() as temporary:
            output = self.prepare(Path(temporary))
            with self.assertRaises(ValueError):
                verify_manifest(output, "checkpoint")
            (output / "train.csv").unlink()
            with self.assertRaises(ValueError):
                verify_manifest(output, "preprocessed")

    def test_rehashed_csv_still_must_match_recorded_source_rows(self) -> None:
        from src.artifacts import validate_preprocessed, write_manifest

        with tempfile.TemporaryDirectory() as temporary:
            output = self.prepare(Path(temporary))
            train = pd.read_csv(output / "train.csv")
            train.loc[0, "PP_SEN"] = "text accidentally copied from a different run"
            train.to_csv(output / "train.csv", index=False)
            write_manifest(output, "preprocessed")
            with self.assertRaises(ValueError):
                validate_preprocessed(output)

    def test_rehashed_group_overlap_is_rejected_independently(self) -> None:
        from src.artifacts import validate_preprocessed, write_manifest

        with tempfile.TemporaryDirectory() as temporary:
            output = self.prepare(Path(temporary))
            groups = read_json(output / "group_ids.json")
            indices = read_json(output / "split_indices.json")
            groups["groups"][indices["validation"][0]] = groups["groups"][indices["train"][0]]
            write_json(output / "group_ids.json", groups)
            write_manifest(output, "preprocessed")
            with self.assertRaises(ValueError):
                validate_preprocessed(output)

    def test_old_schema_is_rejected_instead_of_assumed_group_safe(self) -> None:
        from src.artifacts import validate_preprocessed, write_manifest

        with tempfile.TemporaryDirectory() as temporary:
            output = self.prepare(Path(temporary))
            metadata = read_json(output / "preprocessing.json")
            metadata["schema_version"] = 1
            write_json(output / "preprocessing.json", metadata)
            write_manifest(output, "preprocessed")
            with self.assertRaises(ValueError):
                validate_preprocessed(output)

    def test_manifest_cannot_reference_a_file_outside_its_directory(self) -> None:
        from src.artifacts import verify_manifest, write_manifest

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "artifact"
            output.mkdir()
            (output / "inside.txt").write_text("same", encoding="utf-8")
            (root / "outside.txt").write_text("same", encoding="utf-8")
            manifest = write_manifest(output, "preprocessed")
            manifest["files"]["../outside.txt"] = manifest["files"]["inside.txt"].copy()
            write_json(output / "artifact_manifest.json", manifest)
            with self.assertRaises(ValueError):
                verify_manifest(output, "preprocessed")


class SubmissionTests(unittest.TestCase):
    """Never silently associate predictions with a different row identity."""

    @staticmethod
    def identity(ids: list[str]) -> dict[str, object]:
        """Return the row metadata contract generated by preprocessing."""
        return {"count": len(ids), "id_column": "ID", "ids": ids}

    def test_submission_changes_only_target_and_preserves_literal_strings(self) -> None:
        from src.submission import build_submission

        with tempfile.TemporaryDirectory() as temporary:
            sample = Path(temporary) / "sample.csv"
            sample.write_text("ID,Target,note\n001,0,NA\nNA,0,한글\n", encoding="utf-8-sig")
            result = build_submission(sample, [1, 0], ["anger", "joy"], self.identity(["001", "NA"]))
            self.assertEqual(result.columns.tolist(), ["ID", "Target", "note"])
            self.assertEqual(result.to_dict("list"), {
                "ID": ["001", "NA"], "Target": ["joy", "anger"], "note": ["NA", "한글"],
            })

    def test_id_order_mismatch_is_rejected_even_when_positional_is_allowed(self) -> None:
        from src.submission import build_submission

        with tempfile.TemporaryDirectory() as temporary:
            sample = Path(temporary) / "sample.csv"
            sample.write_text("ID,Target\na,0\nb,0\n", encoding="utf-8")
            for allow_positional in (False, True):
                with self.subTest(allow_positional=allow_positional), self.assertRaises(ValueError):
                    build_submission(sample, [0, 1], ["anger", "joy"], self.identity(["b", "a"]), allow_positional=allow_positional)

    def test_missing_ids_require_explicit_positional_option(self) -> None:
        from src.submission import build_submission

        with tempfile.TemporaryDirectory() as temporary:
            sample = Path(temporary) / "sample.csv"
            sample.write_text("Target\n0\n0\n", encoding="utf-8")
            identity = {"count": 2, "id_column": None, "ids": None}
            with self.assertRaises(ValueError):
                build_submission(sample, [0, 1], ["anger", "joy"], identity)
            result = build_submission(sample, [0, 1], ["anger", "joy"], identity, allow_positional=True)
            self.assertEqual(result["Target"].tolist(), ["anger", "joy"])

    def test_prediction_indices_must_be_integer_and_within_label_range(self) -> None:
        from src.submission import build_submission

        with tempfile.TemporaryDirectory() as temporary:
            sample = Path(temporary) / "sample.csv"
            sample.write_text("ID,Target\na,0\nb,0\n", encoding="utf-8")
            for predictions in ([True, 1], [0.5, 1], [-1, 0], [2, 0], [float("nan"), 0], [0]):
                with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                    build_submission(sample, predictions, ["anger", "joy"], self.identity(["a", "b"]))

    def test_missing_target_and_malformed_identity_are_rejected(self) -> None:
        from src.submission import build_submission

        with tempfile.TemporaryDirectory() as temporary:
            sample = Path(temporary) / "sample.csv"
            sample.write_text("ID\na\nb\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_submission(sample, [0, 1], ["anger", "joy"], self.identity(["a", "b"]))
            sample.write_text("ID,Target\na,0\nb,0\n", encoding="utf-8")
            for identity in (
                {"count": 3, "id_column": "ID", "ids": ["a", "b"]},
                {"count": 2, "id_column": "ID", "ids": ["a", "a"]},
                {"count": 2, "id_column": "ID", "ids": ["a", ""]},
            ):
                with self.subTest(identity=identity), self.assertRaises(ValueError):
                    build_submission(sample, [0, 1], ["anger", "joy"], identity, allow_positional=True)


if __name__ == "__main__":
    unittest.main()
