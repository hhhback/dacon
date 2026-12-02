"""Checkpoint schema/completion checks with explicit fake, unread model bytes.

These tests exercise metadata and integrity validation only. They do not load
weights, import PyTorch/Transformers, or claim a real checkpoint round trip.
"""

from __future__ import annotations

import builtins
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.artifacts import write_manifest
from src.checkpoint import load_checkpoint, read_checkpoint_metadata
from src.io_utils import read_json, write_json


class CheckpointMetadataTests(unittest.TestCase):
    """Reject incomplete or mismatched model artifacts before heavy imports."""

    @staticmethod
    def make_checkpoint(root: Path, finalize: bool = True) -> Path:
        """Write the genuine metadata contract around deliberately fake bytes."""
        root.mkdir(parents=True)
        preprocessing = {
            "schema_version": 2,
            "pretrained_model": "example/offline-model",
            "revision": None,
            "sep_token": "</s>",
            "normalization": "notebook_replace",
            "include_dialogue_id": True,
            "split_strategy": "group",
            "validation_size": 0.25,
            "seed": 1011,
            "split_candidates": 128,
            "test_rows": None,
        }
        training = {
            "schema_version": 2,
            "pretrained_model": "example/offline-model",
            "revision": None,
            "num_labels": 2,
            "max_length": 200,
            "batch_size": 64,
            "epochs": 8,
            "num_workers": 0,
            "learning_rate": 2e-5,
            "model_output": "classifier",
            "pooling": "mean_all_positions_including_padding",
            "seed": 1011,
        }
        write_json(root / "preprocessing.json", preprocessing)
        write_json(root / "training_config.json", training)
        write_json(root / "labels.json", {"classes": ["anger", "joy"]})
        write_json(root / "backbone/config.json", {"model_type": "roberta", "hidden_size": 5})
        write_json(root / "tokenizer/tokenizer_config.json", {"sep_token": "</s>"})
        write_json(root / "best_checkpoint.json", {"epoch": 1, "val_micro_f1": 0.0})
        write_json(root / "history.json", [{"epoch": 1, "val_micro_f1": 0.0}])
        write_json(root / "metrics.json", {"best_micro_f1": 0.0})
        write_json(root / "data_provenance.json", {"schema_version": 2, "split_report": {"group_overlap_count": 0}})
        (root / "model_state.pt").write_bytes(b"fake fixture: metadata tests never load these bytes")
        if finalize:
            write_manifest(root, "checkpoint")
        return root

    @staticmethod
    def no_ml_imports():
        """Fail a test if a schema-only operation imports an optional ML stack."""
        original = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "transformers"}:
                raise AssertionError(f"Unexpected ML import while verifying metadata: {name}")
            return original(name, *args, **kwargs)

        return patch("builtins.__import__", side_effect=guarded)

    def test_complete_metadata_is_verified_without_loading_model_weights(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_checkpoint(Path(temporary) / "checkpoint")
            with self.no_ml_imports():
                metadata = read_checkpoint_metadata(root)
            self.assertEqual(metadata["classes"], ["anger", "joy"])
            self.assertEqual(metadata["preprocessing"]["split_strategy"], "group")
            self.assertEqual(metadata["training"]["model_output"], "classifier")
            self.assertEqual(metadata["manifest"]["artifact_kind"], "checkpoint")

    def test_incomplete_checkpoint_is_rejected_before_model_imports(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_checkpoint(Path(temporary) / "checkpoint", finalize=False)
            with self.no_ml_imports(), self.assertRaisesRegex(ValueError, "incomplete"):
                load_checkpoint(root, "cpu")

    def test_modified_weight_bytes_fail_integrity_before_loading(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_checkpoint(Path(temporary) / "checkpoint")
            (root / "model_state.pt").write_bytes(b"unexpected replacement")
            with self.no_ml_imports(), self.assertRaisesRegex(ValueError, "integrity"):
                load_checkpoint(root, "cpu")

    def test_rehashed_missing_required_checkpoint_file_is_still_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_checkpoint(Path(temporary) / "checkpoint")
            (root / "tokenizer/tokenizer_config.json").unlink()
            write_manifest(root, "checkpoint")
            with self.assertRaisesRegex(ValueError, "required files"):
                read_checkpoint_metadata(root)

    def test_rehashed_training_semantics_must_remain_explicit_and_consistent(self) -> None:
        invalid = (
            ("schema_version", 1), ("schema_version", 2.0), ("num_labels", True), ("num_labels", 3),
            ("max_length", 0), ("max_length", 1.5), ("model_output", None),
            ("pooling", "masked_mean"), ("seed", True), ("pretrained_model", ""),
            ("revision", ""), ("num_workers", -1), ("batch_size", False), ("learning_rate", 0.0),
        )
        with tempfile.TemporaryDirectory() as temporary:
            for index, (key, value) in enumerate(invalid):
                with self.subTest(key=key, value=value):
                    root = self.make_checkpoint(Path(temporary) / f"checkpoint_{index}")
                    training = read_json(root / "training_config.json")
                    training[key] = value
                    write_json(root / "training_config.json", training)
                    write_manifest(root, "checkpoint")
                    with self.assertRaises(ValueError):
                        read_checkpoint_metadata(root)

    def test_missing_input_text_policy_is_not_defaulted_silently(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_checkpoint(Path(temporary) / "checkpoint")
            preprocessing = read_json(root / "preprocessing.json")
            preprocessing.pop("include_dialogue_id")
            write_json(root / "preprocessing.json", preprocessing)
            write_manifest(root, "checkpoint")
            with self.assertRaisesRegex(ValueError, "include_dialogue_id"):
                read_checkpoint_metadata(root)


if __name__ == "__main__":
    unittest.main()
