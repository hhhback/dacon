"""Actual temporal train/predict artifacts and optional TensorFlow CLI checks."""

from contextlib import redirect_stdout
from importlib import util
from io import StringIO
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import joblib
import numpy as np
import pandas as pd

from src.config import make_config
from src.pipeline import predict, train
from src.preprocessing import FEATURE_COLUMNS


PROJECT = Path(__file__).resolve().parents[1]
TF_AVAILABLE = util.find_spec("tensorflow") is not None


def write_cases(root: Path, prefix: str, start: str, days: int, *, observations: int = 4, training: bool = True):
    """Create complete calendar grids; template labels may be deliberately invalid."""
    inputs, targets = root / f"{prefix}_input", root / f"{prefix}_target"
    inputs.mkdir(parents=True)
    targets.mkdir(parents=True)
    step = 1440 // observations
    source_days = pd.date_range(start, periods=days, freq="D")
    for case in range(2):
        name = f"{'CASE' if training else 'TEST'}_{case:02d}"
        timestamps = pd.DatetimeIndex(np.concatenate([
            pd.date_range(day, periods=observations, freq=f"{step}min").to_numpy()
            for day in source_days
        ]))
        daily = np.repeat(np.arange(days, dtype=np.float64), observations)
        minute = np.tile(np.arange(observations, dtype=np.float64), days)
        frame = pd.DataFrame({"시간": timestamps})
        for feature, column in enumerate(FEATURE_COLUMNS[1:]):
            frame[column] = daily * (feature + 1) / 70 + minute / observations + case * 0.2 + feature
        frame.to_csv(inputs / f"{name}.csv", index=False)
        template = pd.DataFrame({
            "시간": (source_days + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            "rate": np.arange(days) * 0.025 + case * 0.01 + 0.1 if training else ["not-a-label"] * days,
            "row_note": [f"{name}:{index}" for index in range(days)],
        })
        template.to_csv(targets / f"{name}.csv", index=False)
    return inputs, targets


def config(experiment="tutorial", **overrides):
    values = {"protocol": "temporal", "temporal_folds": 2, "inner_folds": 2,
              "model_names": ["ridge", "decision_tree"], "best_n": 2,
              "samples_per_day": 4, "sample_period_minutes": 360,
              "feature_policy": "numeric", "excluded_dates": {}, "row_offsets": {},
              "batch_size": 4, "epochs": 1, "max_tensor_mb": 8}
    values.update(overrides)
    return make_config(experiment, values)


def assert_templates(test: unittest.TestCase, output: Path, templates: Path):
    for path in sorted(templates.glob("*.csv")):
        source, result = pd.read_csv(path), pd.read_csv(output / path.name)
        test.assertEqual(len(source), len(result))
        test.assertEqual(source["시간"].tolist(), result["시간"].tolist())
        test.assertEqual(source["row_note"].tolist(), result["row_note"].tolist())
        test.assertTrue(np.isfinite(result["rate"]).all())


class TemporalTabularPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.inputs, cls.targets = write_cases(cls.root, "train", "2024-01-01", 24)
        cls.test_inputs, cls.templates = write_cases(cls.root, "test", "2024-02-01", 6, training=False)
        cls.artifact = cls.root / "temporal_model"
        cls.manifest = train(config(), cls.inputs, cls.targets, cls.artifact)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_independent_outer_dates_and_fold_specific_preprocessing_are_persisted(self):
        self.assertEqual(self.manifest["protocol"], "temporal")
        metrics = json.loads((self.artifact / "metrics.json").read_text())
        self.assertFalse(metrics["outer_validation_used_for_model_selection"])
        self.assertGreater(metrics["warmup_rows_without_evaluation"], 0)
        self.assertEqual(len(metrics["folds"]), 2)
        self.assertEqual(self.manifest["folds"][-1]["role"], "deployment")
        for fold in metrics["folds"]:
            self.assertLess(pd.Timestamp(fold["train_label_end"]), pd.Timestamp(fold["validation_forecast_origin_min"]))
            self.assertLess(pd.Timestamp(fold["train_label_end"]), pd.Timestamp(fold["validation_label_start"]))
        first, second = self.manifest["folds"][:2]
        self.assertLess(first["n_train"], second["n_train"])
        model_first = joblib.load(self.artifact / first["model_file"])
        model_second = joblib.load(self.artifact / second["model_file"])
        self.assertNotEqual(joblib.hash(model_first.fold_models_[0].preprocessor),
                            joblib.hash(model_second.fold_models_[0].preprocessor))
        self.assertGreater(model_first.report_["warmup_rows_excluded"], 0)

    def test_default_deployment_and_explicit_raw_scale_fold_averages(self):
        outputs = {}
        selections = {"default": None, "deployment": [self.manifest["deployment_fold"]],
                      "fold0": [0], "fold1": [1], "mean": [0, 1]}
        for name, selection in selections.items():
            destination = self.root / f"output_{name}"
            predict(self.artifact, self.test_inputs, self.templates, destination, fold_ids=selection)
            assert_templates(self, destination, self.templates)
            outputs[name] = [pd.read_csv(destination / path.name)["rate"].to_numpy()
                             for path in sorted(self.templates.glob("*.csv"))]
        for index in range(2):
            np.testing.assert_allclose(outputs["default"][index], outputs["deployment"][index], atol=1e-12)
            np.testing.assert_allclose(outputs["mean"][index],
                                       (outputs["fold0"][index] + outputs["fold1"][index]) / 2,
                                       atol=1e-12, rtol=1e-12)

    def test_historical_forecast_requires_explicit_replay_and_preserves_templates(self):
        rejected = self.root / "historical_rejected"
        with self.assertRaisesRegex(ValueError, "cutoff"):
            predict(self.artifact, self.inputs, self.targets, rejected)
        self.assertFalse(rejected.exists())
        replay = self.root / "historical_explicit"
        predict(self.artifact, self.inputs, self.targets, replay, allow_historical_inference=True)
        assert_templates(self, replay, self.targets)

    def test_flow_and_explicit_legacy_remain_supported(self):
        for name, cfg in (
            ("flow", config("flow_stacking")),
            ("legacy", config(protocol="legacy", folds=2, deterministic=False)),
        ):
            artifact = self.root / f"{name}_model"
            manifest = train(cfg, self.inputs, self.targets, artifact)
            self.assertEqual(manifest["protocol"], cfg.protocol)
            output = self.root / f"{name}_output"
            predict(artifact, self.test_inputs, self.templates, output)
            assert_templates(self, output, self.templates)
            if name == "flow":
                last = manifest["folds"][-1]
                model = joblib.load(artifact / last["model_file"])
                self.assertEqual(model.meta_model_.n_features_in_, 1)

    def test_misaligned_dates_fail_without_publishing_partial_artifact(self):
        source, target = write_cases(self.root, "invalid", "2024-03-01", 12)
        path = target / "CASE_00.csv"
        frame = pd.read_csv(path)
        frame["시간"] = (pd.to_datetime(frame["시간"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
        frame.to_csv(path, index=False)
        destination = self.root / "invalid_model"
        with self.assertRaisesRegex(ValueError, "aligned sensor day"):
            train(config(), source, target, destination)
        self.assertFalse(destination.exists())


@unittest.skipUnless(TF_AVAILABLE, "TensorFlow is not installed")
class TemporalDeepPipelineTests(unittest.TestCase):
    def test_fixed_epoch_training_cli_inference_and_effective_batch_budget(self):
        import tensorflow as tf

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = write_cases(root, "train", "2024-01-01", 24, observations=32)
            test_source, template = write_cases(root, "test", "2024-02-01", 6, observations=32, training=False)
            cfg = config("dl", samples_per_day=32, sample_period_minutes=45,
                         refit_full=False, deterministic=True, model_names=None)
            artifact = root / "deep_model"
            real_fit = tf.keras.Model.fit
            calls = []

            def checked_fit(model, *args, **kwargs):
                self.assertNotIn("validation_data", kwargs)
                self.assertNotIn("validation_split", kwargs)
                self.assertFalse(any(type(callback).__name__ in {"EarlyStopping", "ModelCheckpoint"}
                                     for callback in kwargs.get("callbacks", [])))
                calls.append(kwargs["epochs"])
                return real_fit(model, *args, **kwargs)

            with mock.patch.object(tf.keras.Model, "fit", new=checked_fit), redirect_stdout(StringIO()):
                manifest = train(cfg, source, target, artifact)
            self.assertEqual(calls, [1, 1])
            self.assertEqual(manifest["deployment_fold"], 1)
            self.assertEqual([fold["role"] for fold in manifest["folds"]], ["evaluation", "evaluation"])
            output = root / "cli_output"
            environment = os.environ.copy()
            environment.update({"TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1",
                                "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "-1",
                                "TF_CPP_MIN_LOG_LEVEL": "2"})
            completed = subprocess.run([
                sys.executable, str(PROJECT / "inference.py"), "--artifact-dir", str(artifact),
                "--test-input-dir", str(test_source), "--template-dir", str(template),
                "--output-dir", str(output),
            ], cwd=root, env=environment, text=True, capture_output=True, timeout=180)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            assert_templates(self, output, template)
            explicit = root / "explicit_last_fold"
            predict(artifact, test_source, template, explicit, fold_ids=[1])
            for path in template.glob("*.csv"):
                np.testing.assert_allclose(pd.read_csv(output / path.name)["rate"],
                                           pd.read_csv(explicit / path.name)["rate"], atol=1e-6, rtol=1e-6)
            oversized = root / "oversized_batch"
            with self.assertRaises(MemoryError):
                predict(artifact, test_source, template, oversized, batch_size=1_000_000)
            self.assertFalse(oversized.exists())


if __name__ == "__main__":
    unittest.main()
