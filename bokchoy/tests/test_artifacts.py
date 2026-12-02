"""Meaningful artifact publication, corruption, and provenance regressions."""

from __future__ import annotations

from pathlib import Path
from unittest import mock
import hashlib
import json
import os
import pickle
import tempfile
import unittest

from src.artifacts import (
    artifact_file, atomic_directory, fingerprint_code, fingerprint_inputs,
    runtime_metadata, seal_artifact, sha256_file, verify_artifact, write_json,
)


class ArtifactTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _sealed(self, name: str = "run"):
        directory = self.root / name
        directory.mkdir()
        (directory / "model.joblib").write_bytes(pickle.dumps({"model": "trusted-test-model"}))
        (directory / "fold_00.weights.h5").write_bytes(b"synthetic-test-weights")
        original = {"artifact_version": 2, "config": {"seed": 1011}, "model_file": "model.joblib"}
        manifest = seal_artifact(directory, original)
        self.assertNotIn("files", original)
        return directory, manifest

    def test_success_publishes_complete_directory_after_context_only(self) -> None:
        destination = self.root / "run"
        with atomic_directory(destination) as stage:
            self.assertFalse(destination.exists())
            self.assertNotEqual(stage, destination)
            (stage / "model.joblib").write_bytes(b"complete model")
            sealed = seal_artifact(stage, {"artifact_version": 2, "config": {"seed": 11}})
        self.assertEqual(verify_artifact(destination), sealed)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["run"])

    def test_failure_leaves_no_partial_output_and_preserves_existing_empty(self) -> None:
        for existing_empty in (False, True):
            destination = self.root / str(existing_empty)
            if existing_empty:
                destination.mkdir()
                identity = destination.stat().st_ino
            with self.assertRaisesRegex(RuntimeError, "injected"):
                with atomic_directory(destination) as stage:
                    (stage / "half-written.joblib").write_bytes(b"partial")
                    raise RuntimeError("injected training failure")
            if existing_empty:
                self.assertEqual(list(destination.iterdir()), [])
                self.assertEqual(destination.stat().st_ino, identity)
            else:
                self.assertFalse(destination.exists())
            self.assertFalse((self.root / f".{destination.name}.lock").exists())
            self.assertEqual(list(self.root.glob(f".{destination.name}.staging-*")), [])

    def test_nonempty_and_concurrent_destination_conflicts_do_not_overwrite(self) -> None:
        occupied = self.root / "occupied"
        occupied.mkdir()
        (occupied / "original.txt").write_text("retain", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            with atomic_directory(occupied):
                self.fail("Occupied directory should fail before body")
        destination = self.root / "run"
        with atomic_directory(destination) as stage:
            with self.assertRaises(FileExistsError):
                with atomic_directory(destination):
                    self.fail("Concurrent writer should fail before body")
            (stage / "done.txt").write_text("complete", encoding="utf-8")
        self.assertEqual((occupied / "original.txt").read_text(), "retain")
        self.assertEqual((destination / "done.txt").read_text(), "complete")

    def test_external_files_added_during_training_are_not_deleted(self) -> None:
        destination = self.root / "run"
        destination.mkdir()
        with self.assertRaises(FileExistsError):
            with atomic_directory(destination) as stage:
                (stage / "model.joblib").write_bytes(b"mine")
                (destination / "other-owner.txt").write_text("keep", encoding="utf-8")
        self.assertEqual((destination / "other-owner.txt").read_text(), "keep")
        self.assertFalse((destination / "model.joblib").exists())

    def test_commit_error_restores_original_empty_directory(self) -> None:
        destination = self.root / "run"
        destination.mkdir()
        with mock.patch("src.artifacts.os.replace", side_effect=OSError("rename failure")):
            with self.assertRaisesRegex(OSError, "rename failure"):
                with atomic_directory(destination) as stage:
                    (stage / "done.txt").write_text("complete", encoding="utf-8")
        self.assertTrue(destination.is_dir())
        self.assertEqual(list(destination.iterdir()), [])
        self.assertEqual(list(self.root.glob(".run.staging-*")), [])

    def test_same_size_tampered_pickle_is_rejected_without_deserialization(self) -> None:
        directory, manifest = self._sealed()
        self.assertEqual(verify_artifact(directory), manifest)
        path = directory / "model.joblib"
        original = path.read_bytes()
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with mock.patch("pickle.loads", side_effect=AssertionError("must not unpickle during validation")):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_artifact(directory)

    def test_every_declared_file_is_checked_and_missing_file_fails(self) -> None:
        directory, _ = self._sealed()
        (directory / "fold_00.weights.h5").write_bytes(b"incomplete")
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            verify_artifact(directory)
        (directory / "fold_00.weights.h5").unlink()
        with self.assertRaises(FileNotFoundError):
            verify_artifact(directory)

    def test_symlink_member_and_destination_are_rejected(self) -> None:
        directory, _ = self._sealed()
        outside = self.root / "outside.joblib"
        source = directory / "model.joblib"
        outside.write_bytes(source.read_bytes())
        source.unlink()
        source.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symlink"):
            verify_artifact(directory)
        destination = self.root / "linked-output"
        destination.symlink_to(directory, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            with atomic_directory(destination):
                self.fail("Symlink output should fail")
        self.assertTrue(outside.exists())

    def test_manifest_structure_paths_duplicate_keys_and_nonfinite_json_fail(self) -> None:
        directory, valid = self._sealed()
        invalid = [
            [], {}, {**valid, "config": []}, {**valid, "files": {}},
            {**valid, "artifact_version": True}, {**valid, "artifact_version": 1},
            {**valid, "files": {"../model.joblib": {"size_bytes": 1, "sha256": "0" * 64}}},
            {**valid, "files": {"C:\\model.joblib": {"size_bytes": 1, "sha256": "0" * 64}}},
            {**valid, "files": {"model.joblib": {"size_bytes": True, "sha256": "0" * 64}}},
            {**valid, "files": {"model.joblib": {"size_bytes": 1, "sha256": "not-a-digest"}}},
        ]
        for value in invalid:
            with self.subTest(value=value):
                (directory / "manifest.json").write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaises(ValueError):
                    verify_artifact(directory)
        for text in ('{"config":{},"config":{}}', '{"seed":NaN}', '{broken'):
            (directory / "manifest.json").write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_artifact(directory)

    def test_unlisted_member_is_not_resolved_from_verified_manifest(self) -> None:
        directory, manifest = self._sealed()
        (directory / "untracked.joblib").write_bytes(b"different run")
        with self.assertRaisesRegex(ValueError, "not declared"):
            artifact_file(directory, "untracked.joblib", manifest)
        for name in ("../model.joblib", "/tmp/model.joblib", "..", "nested\\model.joblib", "C:model.joblib"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                artifact_file(directory, name)

    def test_json_failure_preserves_previous_file_and_no_temp_file(self) -> None:
        path = self.root / "metadata.json"
        write_json(path, {"seed": 11})
        original = path.read_bytes()
        with self.assertRaises(ValueError):
            write_json(path, {"bad": float("nan")})
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_input_fingerprints_are_sorted_path_independent_and_detect_changes(self) -> None:
        sensor, target = self.root / "sensor", self.root / "target"
        sensor.mkdir()
        target.mkdir()
        for directory in (sensor, target):
            (directory / "CASE_02.csv").write_bytes(b"two")
            (directory / "CASE_01.csv").write_bytes(b"one")
        weather = self.root / "weather.csv"
        weather.write_bytes(b"weather")
        result = fingerprint_inputs(sensor, target, weather)
        self.assertEqual([(r["role"], r["name"]) for r in result], sorted((r["role"], r["name"]) for r in result))
        self.assertNotIn(str(self.root), json.dumps(result))
        before = result[0]["sha256"]
        (sensor / "CASE_01.csv").write_bytes(b"changed")
        self.assertNotEqual(fingerprint_inputs(sensor, target, weather)[0]["sha256"], before)
        self.assertEqual(sha256_file(weather), hashlib.sha256(b"weather").hexdigest())

    def test_source_fingerprint_excludes_tests_and_caches(self) -> None:
        source, tests = self.root / "src", self.root / "tests"
        source.mkdir()
        tests.mkdir()
        (source / "model.py").write_text("MODEL = 1\n", encoding="utf-8")
        (self.root / "train.py").write_text("from src import model\n", encoding="utf-8")
        (tests / "test_model.py").write_text("pass\n", encoding="utf-8")
        records = fingerprint_code(self.root)
        self.assertEqual([r["name"] for r in records], ["src/model.py", "train.py"])
        (tests / "test_model.py").write_text("# changed tests\n", encoding="utf-8")
        self.assertEqual(fingerprint_code(self.root), records)
        (source / "model.py").write_text("MODEL = 2\n", encoding="utf-8")
        self.assertNotEqual(fingerprint_code(self.root), records)

    def test_runtime_records_only_allowlisted_environment_without_importing_tf(self) -> None:
        with mock.patch.dict(os.environ, {"PYTHONHASHSEED": "1011", "SECRET_TOKEN_FOR_TEST": "never-record"}), \
             mock.patch.dict("sys.modules", {"tensorflow": None}):
            result = runtime_metadata()
        self.assertEqual(result["environment"]["PYTHONHASHSEED"], "1011")
        self.assertNotIn("SECRET_TOKEN_FOR_TEST", result["environment"])
        self.assertNotIn("never-record", json.dumps(result))
        self.assertNotIn("tensorflow_runtime", result)
        self.assertIn("python", result)


if __name__ == "__main__":
    unittest.main()
