"""Regression tests for invalid inputs, transaction failures and CLI publication."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import inference
import train
from src.artifacts import EmbeddingTable, load_embeddings, save_embeddings
from src.data import read_articles, read_history, validate_history
from src.utils import atomic_path, normalize_ids, positive_int, staged_run, validate_seed


class ValidationTests(unittest.TestCase):
    def test_counts_and_seeds_reject_bool_float_negative_overflow(self):
        for value in [True, False, 1.0, -1, 0, "3"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                positive_int(value, "count")
        for value in [-1, 2**32, True, 3.5]:
            with self.subTest(seed=value), self.assertRaises(ValueError):
                validate_seed(value)
        self.assertEqual(validate_seed(0), 0)

    def test_missing_nonscalar_and_colliding_ids_are_rejected(self):
        for value in [None, np.nan, pd.NA, True, [], {}, "  ", "a\x00b"]:
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                normalize_ids([value])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            normalize_ids([1, "1"], unique=True)
        self.assertEqual(normalize_ids(["NA", "NULL", "001", 2]), ["NA", "NULL", "001", "2"])

    def test_direct_dataframe_validation_does_not_mutate_caller(self):
        frame = pd.DataFrame({"userID": [2, 2], "articleID": [3, 3]})
        result = validate_history(frame)
        self.assertEqual(result["articleID"].tolist(), ["3", "3"])
        self.assertEqual(frame["articleID"].tolist(), [3, 3])
        with self.assertRaises(ValueError):
            validate_history(pd.DataFrame([["u", "u", "a"]], columns=["userID", "userID", "articleID"]))

    def test_csv_literal_na_ids_bom_and_projected_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text("\ufeffuserID,articleID,title\nNA,NULL,NA\n001,02,\n", encoding="utf-8")
            history = read_history(path, ["userID", "articleID"])
            self.assertEqual(history.columns.tolist(), ["userID", "articleID"])
            self.assertEqual(history.values.tolist(), [["NA", "NULL"], ["001", "02"]])
            articles = read_articles(path)
            self.assertTrue(articles["title"].isna().all())
            path.write_text("userID,articleID,articleID\nu,a,b\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_history(path)

    def test_embedding_rejects_non_numeric_or_overflow_without_warning(self):
        for vectors in [[[1e100]], [[1j]], [["1"]], [[np.inf]]]:
            with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                EmbeddingTable(["a"], vectors, "text")
        with self.assertRaises(ValueError):
            EmbeddingTable(["a"], [[1]], "text", metadata=[])


class ArtifactTests(unittest.TestCase):
    def test_malformed_npz_schema_id_shape_and_json_fail_clearly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.npz"
            valid = {"schema_version": 1, "method": "text", "num_articles": 1, "embedding_dim": 1, "metadata": {}}
            cases = [([], ["a"]), ({**valid, "metadata": []}, ["a"]), ({**valid, "num_articles": True}, ["a"]),
                     ({**valid, "embedding_dim": 2}, ["a"]), (valid, [["a"]]), ({**valid, "method": 1}, ["a"])]
            for payload, ids in cases:
                with self.subTest(payload=payload, ids=ids):
                    np.savez(path, vectors=np.ones((1, 1)), article_ids=np.asarray(ids), metadata_json=np.asarray(json.dumps(payload)))
                    with self.assertRaisesRegex(ValueError, "Invalid embedding artifact"):
                        load_embeddings(path)
            path.write_bytes(b"not an NPZ")
            with self.assertRaisesRegex(ValueError, "Invalid embedding artifact"):
                load_embeddings(path)

    def test_invalid_metadata_save_leaves_previous_artifact_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            table = EmbeddingTable(["a"], [[1]], "text")
            path = save_embeddings(table, root)
            before = path.read_bytes()
            table.metadata["bad"] = float("nan")
            with self.assertRaises(ValueError):
                save_embeddings(table, root)
            self.assertEqual(path.read_bytes(), before)

    def test_embedded_metadata_wins_over_stale_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_embeddings(EmbeddingTable(["a"], [[2]], "text", {"version": 2}), root)
            (root / "metadata.json").write_text('{}')
            with self.assertLogs("src.artifacts", level="WARNING"):
                table = load_embeddings(root)
            self.assertEqual(table.metadata["version"], 2)


class TransactionTests(unittest.TestCase):
    def test_atomic_writer_failure_preserves_old_bytes_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output.csv"
            path.write_bytes(b"old")
            with self.assertRaises(RuntimeError):
                with atomic_path(path) as temporary:
                    temporary.write_bytes(b"partial")
                    raise RuntimeError("injected writer failure")
            self.assertEqual(path.read_bytes(), b"old")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_no_overwrite_detects_destination_created_during_write(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output.csv"
            with self.assertRaises(FileExistsError):
                with atomic_path(path, overwrite=False) as temporary:
                    temporary.write_bytes(b"mine")
                    path.write_bytes(b"other writer")
            self.assertEqual(path.read_bytes(), b"other writer")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_failed_run_never_replaces_previous_model(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            save_embeddings(EmbeddingTable(["a"], [[2]], "text"), run)
            before = (run / "embeddings.npz").read_bytes()
            with self.assertRaises(RuntimeError):
                with staged_run(run, overwrite=True) as stage:
                    (stage / "new.pt").write_bytes(b"partial")
                    raise RuntimeError("injected training failure")
            self.assertEqual((run / "embeddings.npz").read_bytes(), before)
            self.assertEqual(list(run.parent.iterdir()), [run])

    def test_backup_cleanup_failure_does_not_misreport_published_run(self):
        import shutil
        real_remove = shutil.rmtree
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            save_embeddings(EmbeddingTable(["a"], [[2]], "text"), run)
            def fail_backup(path, *args, **kwargs):
                if "-backup-" in str(path):
                    raise PermissionError("injected cleanup failure")
                return real_remove(path, *args, **kwargs)
            with patch("src.utils.shutil.rmtree", side_effect=fail_backup):
                with self.assertLogs("src.utils", level="WARNING"):
                    with staged_run(run, overwrite=True) as stage:
                        save_embeddings(EmbeddingTable(["b"], [[3]], "text"), stage)
            self.assertEqual(load_embeddings(run).article_ids, ["b"])
            self.assertEqual(len(list(run.parent.glob(".run-backup-*"))), 1)

    def test_successful_run_replaces_model_and_preserves_unrelated_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            save_embeddings(EmbeddingTable(["a"], [[2]], "text"), run)
            with staged_run(run, overwrite=True) as stage:
                save_embeddings(EmbeddingTable(["b"], [[3]], "text"), stage)
            self.assertEqual(load_embeddings(run).article_ids, ["b"])
            (run / "notes.txt").write_text("keep")
            with self.assertRaisesRegex(ValueError, "unrelated"):
                with staged_run(run, overwrite=True):
                    self.fail("Unrelated files were accepted")
            self.assertEqual((run / "notes.txt").read_text(), "keep")


class CLITransactionTests(unittest.TestCase):
    def test_late_inference_failure_does_not_publish_partial_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_embeddings(EmbeddingTable(["a", "b"], [[0], [1]], "text"), root / "model")
            (root / "history.csv").write_text("userID,articleID\nu,a\nv,b\n")
            (root / "catalog.csv").write_text("articleID\nb\n")
            output = root / "result.csv"
            output.write_bytes(b"old result")
            with self.assertRaises(SystemExit) as raised:
                inference.main(["users", "--model-dir", str(root / "model"), "--view-log", str(root / "history.csv"),
                                "--articles", str(root / "catalog.csv"), "--output", str(output), "--overwrite",
                                "--search-backend", "numpy", "--top-k", "1", "--candidate-k", "1",
                                "--exclude-seen", "--query-batch-size", "1"])
            self.assertEqual(raised.exception.code, 2)
            self.assertEqual(output.read_bytes(), b"old result")
            self.assertFalse(list(root.glob(".result-*")))

    def test_training_failure_and_changed_input_are_not_published(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            history = root / "history.csv"
            history.write_text("userID,articleID\nu,a\n")
            arguments = ["deepwalk", "--view-log", str(history), "--output-dir", str(root / "run"), "--hash-inputs"]
            with patch.object(train, "_fit", side_effect=RuntimeError("injected")):
                with self.assertRaises(SystemExit):
                    train.main(arguments)
            self.assertFalse((root / "run").exists())
            def mutate_input(args, stage):
                history.write_text("userID,articleID\nu,b\n")
                return EmbeddingTable(["a"], [[1]], "deepwalk")
            with patch.object(train, "_fit", side_effect=mutate_input):
                with self.assertRaises(SystemExit):
                    train.main(arguments)
            self.assertFalse((root / "run").exists())
            self.assertFalse(list(root.glob(".run-*")))


if __name__ == "__main__":
    unittest.main()
