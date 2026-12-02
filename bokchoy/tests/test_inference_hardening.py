"""Integrity-before-load, case streaming, and failure-atomic inference tests."""

from __future__ import annotations

from pathlib import Path
from unittest import mock
import gc
import json
import shutil
import tempfile
import unittest
import weakref

import numpy as np
import pandas as pd

from src import data
from src.artifacts import seal_artifact
from src.config import make_config
from src.pipeline import _train_legacy, predict
from src.preprocessing import SensorPreprocessor


class InferenceHardeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.inputs = cls.root / "train_input"
        cls.targets = cls.root / "train_target"
        cls.test_inputs = cls.root / "test_input"
        cls.templates = cls.root / "templates"
        for directory in (cls.inputs, cls.targets, cls.test_inputs, cls.templates):
            directory.mkdir()
        for number in range(4):
            cls._write_case(cls.inputs, cls.targets, f"CASE_{number:02d}", number)
        for number in range(3):
            cls._write_case(cls.test_inputs, cls.templates, f"TEST_{number:02d}", number + 10)
        cfg = make_config("flow_stacking", {
            "protocol": "legacy", "model_names": ["ridge"], "folds": 2,
            "best_n": 1, "input_iqr": None, "target_outlier_iqr": None,
        })
        cls.original = cls.root / "original"
        manifest = _train_legacy(cfg, cls.inputs, cls.targets, cls.original)
        manifest["protocol"] = "legacy"
        seal_artifact(cls.original, manifest)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    @staticmethod
    def _write_case(inputs: Path, targets: Path, case_id: str, offset: int) -> None:
        times = pd.date_range("2024-01-01", periods=16, freq="12h")
        row = np.arange(16, dtype=float)
        pd.DataFrame({
            "시간": times.astype(str), "sensor_a": 1.2 + row / 10 + offset / 100,
            "sensor_b": 3.4 + np.sin(row / 3) + offset / 100,
        }).to_csv(inputs / f"{case_id}.csv", index=False)
        pd.DataFrame({
            "시간": pd.date_range("2024-01-02", periods=8, freq="D").astype(str),
            "rate": 0.2 + np.arange(8) / 50 + offset / 100,
            "row_note": [f"{case_id}-{i}" for i in range(8)],
        }).to_csv(targets / f"{case_id}.csv", index=False)

    def setUp(self) -> None:
        self.case_root = self.root / self._testMethodName
        self.case_root.mkdir()
        self.artifact = self.case_root / "artifact"
        shutil.copytree(self.original, self.artifact)
        self.output = self.case_root / "output"

    def _manifest(self) -> dict:
        return json.loads((self.artifact / "manifest.json").read_text(encoding="utf-8"))

    def _replace_manifest(self, manifest: dict) -> None:
        # The manifest is intentionally not self-hashed; semantic validation must
        # reject a bad reference even when all declared file bytes remain valid.
        (self.artifact / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def _predict(self):
        return predict(self.artifact, self.test_inputs, self.templates, self.output)

    def test_tampering_is_checked_before_any_joblib_load(self) -> None:
        path = self.artifact / "model.joblib"
        content = path.read_bytes()
        path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
        with mock.patch("src.pipeline.joblib.load") as load:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self._predict()
            load.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_case_streaming_releases_previous_sensor_tensor_and_loads_model_once(self) -> None:
        original_transform, original_iterator = SensorPreprocessor.transform, data.iter_cases
        latest = [None]
        transformed = []

        def tracked_transform(preprocessor, cases, weather=None):
            self.assertEqual(len(cases), 1, "Inference must transform one case at a time")
            result = original_transform(preprocessor, cases, weather)
            latest[0] = weakref.ref(result[0].X)
            transformed.append(result[0].case_id)
            return result

        def tracked_iterator(*args, **kwargs):
            for raw_case in original_iterator(*args, **kwargs):
                if latest[0] is not None:
                    gc.collect()
                    self.assertIsNone(latest[0](), "The previous case sensor tensor is retained")
                yield raw_case

        import joblib
        original_load = joblib.load
        with mock.patch("src.pipeline.load_cases", side_effect=AssertionError("Do not materialize all inference cases")), \
             mock.patch("src.data.iter_cases", side_effect=tracked_iterator), \
             mock.patch.object(SensorPreprocessor, "transform", tracked_transform), \
             mock.patch("src.pipeline.joblib.load", wraps=original_load) as load:
            paths = self._predict()
        model_loads = [call for call in load.call_args_list if Path(call.args[0]).name == "model.joblib"]
        self.assertEqual(len(model_loads), 1)
        self.assertEqual(transformed, ["TEST_00", "TEST_01", "TEST_02"])
        self.assertEqual(len(paths), 3)
        for path in paths:
            result = pd.read_csv(path)
            template = pd.read_csv(self.templates / path.name)
            self.assertEqual(result["row_note"].tolist(), template["row_note"].tolist())
            self.assertTrue(np.isfinite(result["rate"]).all())

    def test_late_case_failure_publishes_no_partial_submissions(self) -> None:
        original = SensorPreprocessor.transform
        calls = [0]

        def fail_on_second(preprocessor, cases, weather=None):
            calls[0] += 1
            if calls[0] == 2:
                raise ValueError("injected second-case preprocessing failure")
            return original(preprocessor, cases, weather)

        with mock.patch.object(SensorPreprocessor, "transform", fail_on_second):
            with self.assertRaisesRegex(ValueError, "second-case"):
                self._predict()
        self.assertEqual(calls[0], 2)
        self.assertFalse(self.output.exists())
        self.assertFalse((self.case_root / ".output.lock").exists())

    def test_bad_required_manifest_fields_fail_before_deserialization(self) -> None:
        original = self._manifest()
        invalid = [
            {**original, "preprocessor": None},
            {**original, "target": 123},
            {**original, "feature_names": ["same", "same"]},
            {**original, "feature_names": [None]},
            {key: value for key, value in original.items() if key != "model_file"},
        ]
        for manifest in invalid:
            with self.subTest(manifest=manifest):
                self._replace_manifest(manifest)
                with mock.patch("src.pipeline.joblib.load") as load:
                    with self.assertRaises(ValueError):
                        self._predict()
                    load.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_unsafe_or_unindexed_references_fail_before_deserialization(self) -> None:
        original = self._manifest()
        (self.artifact / "unindexed.joblib").write_bytes(b"other run")
        for reference in ("../model.joblib", "nested\\model.joblib", "unindexed.joblib"):
            self._replace_manifest({**original, "model_file": reference})
            with self.subTest(reference=reference), mock.patch("src.pipeline.joblib.load") as load:
                with self.assertRaises(ValueError):
                    self._predict()
                load.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_deep_fold_schema_is_checked_before_objects_or_tensorflow_load(self) -> None:
        directory = self.case_root / "deep"
        directory.mkdir()
        for name in ("preprocessor.joblib", "target.joblib", "scaler.joblib", "weights.h5"):
            (directory / name).write_bytes(b"must-not-load")
        cfg = make_config("dl", {"protocol": "legacy"})
        base = {
            "artifact_version": 2, "protocol": "legacy", "config": cfg.to_dict(),
            "feature_names": ["sensor_a", "sensor_b"],
            "preprocessor": "preprocessor.joblib", "target": "target.joblib",
        }
        normal_fold = {"id": 0, "input_shape": [1440, 2], "weights": "weights.h5", "scaler": "scaler.joblib"}
        for records in (
            [], [{**normal_fold, "id": True}], [{**normal_fold, "input_shape": [1440, 999]}],
            [normal_fold, normal_fold], [{**normal_fold, "weights": "missing-from-index.h5"}],
        ):
            with self.subTest(folds=records):
                seal_artifact(directory, {**base, "folds": records})
                with mock.patch("src.pipeline.joblib.load") as load:
                    with self.assertRaises(ValueError):
                        predict(directory, self.test_inputs, self.templates, self.output)
                    load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
