"""Subprocess checks that exercise the offline, path-driven command-line API."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CommandLineTests(unittest.TestCase):
    """Run entrypoints with network-dependent services disabled."""

    def run_cli(self, script: str, *arguments: str) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        environment.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            WANDB_MODE="disabled",
            TOKENIZERS_PARALLELISM="false",
        )
        return subprocess.run(
            [sys.executable, str(PROJECT_ROOT / script), *arguments],
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=40,
            check=False,
        )

    def test_help_for_every_entrypoint_requires_no_model_download(self) -> None:
        for script in ("preprocess.py", "train.py", "inference.py"):
            with self.subTest(script=script):
                result = self.run_cli(script, "--help")
                self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
                self.assertIn("usage:", result.stdout.lower())

    def test_preprocessing_cli_offline_outputs_and_order(self) -> None:
        with tempfile.TemporaryDirectory(prefix="speaker test ") as temporary:
            root = Path(temporary)
            train_path = root / "raw train.csv"
            test_path = root / "raw test.csv"
            output = root / "prepared output"
            notebook = root / "untouched.ipynb"
            notebook_contents = b'{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}\n'
            notebook.write_bytes(notebook_contents)
            train = pd.DataFrame(
                {
                    "Utterance": [f"Sentence {index}" for index in range(24)],
                    "Speaker": ["A" if index % 2 else "B" for index in range(24)],
                    "Dialogue_ID": [index // 3 for index in range(24)],
                    "Target": ["joy" if index % 2 else "anger" for index in range(24)],
                }
            )
            test = pd.DataFrame(
                {
                    "ID": ["TEST_2", "TEST_0", "TEST_1"],
                    "Utterance": ["third row first", "한글 문장", "last row"],
                    "Speaker": ["C", "A", "B"],
                    "Dialogue_ID": [2, 0, 1],
                }
            )
            train.to_csv(train_path, index=False, encoding="utf-8-sig")
            test.to_csv(test_path, index=False, encoding="utf-8-sig")

            result = self.run_cli(
                "preprocess.py",
                "--train-csv", str(train_path),
                "--test-csv", str(test_path),
                "--output-dir", str(output),
                "--sep-token", "</s>",
                "--validation-size", "0.25",
                "--seed", "1011",
                "--local-files-only",
            )

            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            expected_files = {
                "train.csv", "validation.csv", "train_full.csv", "test.csv",
                "labels.json", "preprocessing.json", "split_indices.json", "test_rows.json",
                "group_ids.json", "split_report.json", "artifact_manifest.json",
            }
            self.assertTrue(expected_files.issubset({path.name for path in output.iterdir()}))
            full = pd.read_csv(output / "train_full.csv", encoding="utf-8-sig")
            actual_train = pd.read_csv(output / "train.csv", encoding="utf-8-sig")
            actual_validation = pd.read_csv(output / "validation.csv", encoding="utf-8-sig")
            actual_test = pd.read_csv(output / "test.csv", encoding="utf-8-sig")
            self.assertEqual((len(full), len(actual_train), len(actual_validation), len(actual_test)), (24, 18, 6, 3))
            self.assertEqual(full["labels"].tolist(), [1 if index % 2 else 0 for index in range(24)])
            self.assertEqual(
                actual_test["PP_SEN"].tolist(),
                ["third row first </s> C </s> 2", "한글 문장 </s> A </s> 0", "last row </s> B </s> 1"],
            )
            labels = json.loads((output / "labels.json").read_text(encoding="utf-8-sig"))
            self.assertEqual(labels["classes"], ["anger", "joy"])
            indices = json.loads((output / "split_indices.json").read_text(encoding="utf-8-sig"))
            self.assertFalse(set(indices["train"]) & set(indices["validation"]))
            self.assertEqual(sorted(indices["train"] + indices["validation"]), list(range(24)))
            pd.testing.assert_frame_equal(actual_train, full.iloc[indices["train"]].reset_index(drop=True))
            pd.testing.assert_frame_equal(actual_validation, full.iloc[indices["validation"]].reset_index(drop=True))
            metadata = json.loads((output / "preprocessing.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["schema_version"], 2)
            self.assertEqual(metadata["split_strategy"], "group")
            groups = json.loads((output / "group_ids.json").read_text(encoding="utf-8"))["groups"]
            self.assertFalse({groups[index] for index in indices["train"]} & {groups[index] for index in indices["validation"]})
            self.assertEqual(notebook.read_bytes(), notebook_contents)
            self.assertEqual(list(output.rglob("*.ipynb")), [])

    def test_invalid_validation_size_exits_with_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "train.csv"
            pd.DataFrame(
                {
                    "Utterance": [f"row {index}" for index in range(20)],
                    "Speaker": ["A"] * 20,
                    "Dialogue_ID": list(range(20)),
                    "Target": ["anger", "joy"] * 10,
                }
            ).to_csv(source, index=False)
            result = self.run_cli(
                "preprocess.py",
                "--train-csv", str(source),
                "--output-dir", str(root / "output"),
                "--sep-token", "</s>",
                "--validation-size", "1",
            )
            self.assertNotEqual(result.returncode, 0)

    def test_same_seed_repeated_cli_runs_write_identical_data_and_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "train.csv"
            pd.DataFrame({
                "Utterance": [f"row {index}" for index in range(32)],
                "Speaker": ["A", "B"] * 16,
                "Dialogue_ID": [index // 2 for index in range(32)],
                "Target": ["anger", "joy"] * 16,
            }).to_csv(source, index=False)
            outputs = [root / "first", root / "second"]
            for output in outputs:
                result = self.run_cli(
                    "preprocess.py", "--train-csv", str(source), "--output-dir", str(output),
                    "--sep-token", "</s>", "--validation-size", "0.25", "--seed", "1011",
                )
                self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            for filename in ("train.csv", "validation.csv", "train_full.csv", "labels.json", "group_ids.json", "split_indices.json", "split_report.json"):
                with self.subTest(filename=filename):
                    self.assertEqual((outputs[0] / filename).read_bytes(), (outputs[1] / filename).read_bytes())

    def test_explicit_row_mode_preserves_original_sklearn_split(self) -> None:
        from sklearn.model_selection import train_test_split

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "train.csv"
            frame = pd.DataFrame({
                "Utterance": [f"row {index}" for index in range(24)],
                "Speaker": ["A", "B"] * 12,
                "Dialogue_ID": [index // 3 for index in range(24)],
                "Target": ["anger", "joy"] * 12,
            })
            frame.to_csv(source, index=False)
            output = root / "prepared"
            result = self.run_cli(
                "preprocess.py", "--train-csv", str(source), "--output-dir", str(output),
                "--sep-token", "</s>", "--validation-size", "0.25", "--seed", "1011",
                "--split-strategy", "row",
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            reference_train, reference_validation = train_test_split(
                list(range(len(frame))), test_size=0.25, random_state=1011,
                stratify=[0, 1] * 12,
            )
            actual = json.loads((output / "split_indices.json").read_text(encoding="utf-8"))
            self.assertEqual(actual, {"train": reference_train, "validation": reference_validation})

    def test_excluded_dialogue_id_is_recorded_without_weakening_group_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "train.csv"
            pd.DataFrame({
                "Utterance": [f"row {index}" for index in range(24)],
                "Speaker": ["A", "B"] * 12,
                "Dialogue_ID": [index // 2 for index in range(24)],
                "Target": ["anger", "joy"] * 12,
            }).to_csv(source, index=False)
            output = root / "prepared"
            result = self.run_cli(
                "preprocess.py", "--train-csv", str(source), "--output-dir", str(output),
                "--sep-token", "</s>", "--validation-size", "0.25", "--exclude-dialogue-id",
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            metadata = json.loads((output / "preprocessing.json").read_text(encoding="utf-8"))
            self.assertFalse(metadata["include_dialogue_id"])
            self.assertEqual(metadata["split_strategy"], "group")
            full = pd.read_csv(output / "train_full.csv")
            self.assertEqual(full.loc[0, "PP_SEN"], "row 0 </s> A")
            self.assertEqual(full.loc[1, "PP_SEN"], "row 1 </s> B")


if __name__ == "__main__":
    unittest.main()
