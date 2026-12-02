"""Atomic publication, inference snapshots and corrupt-bundle regression checks."""
from __future__ import annotations

import json
import contextlib
import io
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from src.artifacts import ARTIFACT_VERSION, artifact_directory, load_artifacts, save_artifacts
from src.config import TrainingConfig
from src.pipeline import TCPipeline
from src.utils import sha256_file


def refresh_manifest(directory: Path, name: str) -> None:
    """Update one digest so tests can reach deeper metadata validation."""
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    changed = directory / name
    manifest["files"][name] = {"sha256": sha256_file(changed), "size_bytes": changed.stat().st_size}
    path.write_text(json.dumps(manifest), encoding="utf-8")


def refresh_model_digest(directory: Path) -> None:
    """Synchronize checksums after deliberately changing a binary test fixture."""
    path = directory / "training_report.json"
    report = json.loads(path.read_text())
    report["model_sha256"] = sha256_file(directory / "model.joblib")
    path.write_text(json.dumps(report), encoding="utf-8")
    refresh_manifest(directory, "model.joblib")
    refresh_manifest(directory, path.name)


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shared = tempfile.TemporaryDirectory()
        cls.root = Path(cls.shared.name)
        rng = np.random.RandomState(31)
        cls.train = pd.DataFrame({
            "ID": [f"train-{index:03d}" for index in range(18)],
            "number_of_elements": rng.randint(1, 6, 18),
            "mean_atomic_mass": rng.uniform(1, 10, 18),
            "x": rng.normal(size=18),
            "critical_temp": rng.uniform(2, 20, 18),
        })
        cls.test = cls.train.drop(columns="critical_temp").iloc[:5].copy()
        cls.test["ID"] = [f"test-{index:03d}" for index in range(len(cls.test))]
        cls.train_csv = cls.root / "train.csv"
        cls.train.to_csv(cls.train_csv, index=False)
        cls.pipelines, cls.bundles = {}, {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for mode in ("legacy", "fold-local"):
                pipeline = TCPipeline(TrainingConfig(variant="baseline", cv=2, cv_mode=mode, n_jobs=1)).fit(cls.train)
                cls.pipelines[mode] = pipeline
                destination = cls.root / mode
                save_artifacts(pipeline, destination, train_csv=cls.train_csv)
                cls.bundles[mode] = destination

    @classmethod
    def tearDownClass(cls) -> None:
        cls.shared.cleanup()

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def clone_bundle(self, mode: str = "legacy") -> Path:
        destination = self.directory / "bundle"
        shutil.copytree(self.bundles[mode], destination)
        return destination

    def test_roundtrip_preserves_predictions_and_strips_only_snapshot_arrays(self) -> None:
        for mode, pipeline in self.pipelines.items():
            with self.subTest(mode=mode):
                restored = load_artifacts(self.bundles[mode])
                np.testing.assert_allclose(restored.predict(self.test), pipeline.predict(self.test), atol=0, rtol=0)
                self.assertTrue(hasattr(pipeline, "oof_frame_"))
                self.assertTrue(hasattr(pipeline, "training_mask_"))
                self.assertTrue(hasattr(pipeline.ensemble_, "oof_predictions_"))
                for name in ("oof_frame_", "training_mask_"):
                    self.assertFalse(hasattr(restored, name))
                for name in ("oof_predictions_", "fold_details_", "training_mask_"):
                    self.assertFalse(hasattr(restored.ensemble_, name))
                self.assertEqual(len(pd.read_csv(self.bundles[mode] / "oof_predictions.csv")), pipeline.report_["rows_used"])

    def test_per_fold_feature_metadata_is_explicit(self) -> None:
        path = self.bundles["fold-local"]
        selection = json.loads((path / "selected_features.json").read_text())
        self.assertEqual(selection["schema_version"], ARTIFACT_VERSION)
        self.assertEqual(selection["scope"], "per-fold")
        self.assertTrue(selection["union_is_informational"])
        self.assertEqual(selection["selected_features_by_fold"], self.pipelines["fold-local"].selected_features_by_fold_)
        manifest = json.loads((path / "manifest.json").read_text())
        self.assertTrue({"model.joblib", "training_report.json", "selected_features.json", "oof_predictions.csv"}.issubset(manifest["files"]))

    def test_feature_engineering_exports_each_fold_importance(self) -> None:
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            self.skipTest("LightGBM is not installed in this baseline-only environment.")
        rng = np.random.RandomState(7)
        train = pd.DataFrame(rng.normal(size=(50, 24)), columns=[f"feature_{index:02d}" for index in range(24)])
        train.insert(0, "ID", [f"row-{index:03d}" for index in range(50)])
        train["critical_temp"] = 3 * train["feature_00"] + rng.normal(size=50)
        config = TrainingConfig(cv=2, n_jobs=1, selection_iterations=2, selection_top_k=12)
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline = TCPipeline(config).fit(train)
        input_path = self.directory / "fe.csv"
        train.to_csv(input_path, index=False)
        destination = self.directory / "fe"
        save_artifacts(pipeline, destination, train_csv=input_path)
        for index, bundle in enumerate(pipeline.ensemble_.fold_bundles_, start=1):
            actual = pd.read_csv(destination / f"feature_importance_fold_{index:02d}.csv")
            pd.testing.assert_frame_equal(actual, bundle.preprocessor.selector_.importance_)
        restored = load_artifacts(destination)
        test = train.drop(columns="critical_temp").iloc[:4]
        np.testing.assert_allclose(restored.predict(test), pipeline.predict(test), atol=0, rtol=0)

    def test_generic_directory_publication_is_complete_and_nonoverwriting(self) -> None:
        destination = self.directory / "result"
        destination.mkdir()
        with artifact_directory(destination) as staging:
            (staging / "first.txt").write_text("first")
            self.assertEqual(list(destination.iterdir()), [])
            (staging / "second.txt").write_text("second")
        self.assertEqual({p.name for p in destination.iterdir()}, {"first.txt", "second.txt"})
        with self.assertRaises(FileExistsError):
            with artifact_directory(destination):
                self.fail("Occupied output must not yield staging.")
        self.assertEqual((destination / "first.txt").read_text(), "first")

    def test_partial_output_is_removed_and_empty_destination_stays_untouched(self) -> None:
        destination = self.directory / "empty"
        destination.mkdir()
        before = destination.stat().st_ino
        with self.assertRaisesRegex(OSError, "simulated"):
            with artifact_directory(destination) as staging:
                (staging / "half-written.txt").write_text("partial")
                raise OSError("simulated write failure")
        self.assertEqual(list(destination.iterdir()), [])
        self.assertEqual(destination.stat().st_ino, before)
        self.assertEqual(list(self.directory.iterdir()), [destination])

    def test_serialization_and_late_metadata_failures_do_not_publish(self) -> None:
        from src import artifacts
        for late in (False, True):
            destination = self.directory / ("late" if late else "early")
            destination.mkdir()
            if late:
                original = artifacts.write_json
                def broken_write(path, value):
                    if Path(path).name == "training_report.json":
                        raise OSError("simulated metadata failure")
                    return original(path, value)
                target, replacement = "src.artifacts.write_json", broken_write
            else:
                target, replacement = "src.artifacts.joblib.dump", OSError("simulated serialization failure")
            with patch(target, side_effect=replacement), self.assertRaisesRegex(OSError, "simulated"):
                save_artifacts(self.pipelines["legacy"], destination, train_csv=self.train_csv)
            self.assertEqual(list(destination.iterdir()), [])
            self.assertFalse(any(".staging-" in path.name for path in self.directory.iterdir()))

    def test_publication_failure_does_not_leave_a_partial_absent_output(self) -> None:
        destination = self.directory / "output"
        with patch("src.artifacts.os.rename", side_effect=OSError("simulated rename failure")):
            with self.assertRaisesRegex(OSError, "simulated"):
                with artifact_directory(destination) as staging:
                    (staging / "complete.txt").write_text("ready")
        self.assertFalse(destination.exists())
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_new_file_at_destination_during_staging_is_not_overwritten(self) -> None:
        destination = self.directory / "output"
        with self.assertRaises(FileExistsError):
            with artifact_directory(destination) as staging:
                (staging / "ours.txt").write_text("ours")
                destination.mkdir()
                (destination / "other.txt").write_text("other writer")
        self.assertEqual((destination / "other.txt").read_text(), "other writer")
        self.assertFalse((destination / "ours.txt").exists())

    def test_training_input_change_is_rejected_before_and_during_save(self) -> None:
        destination = self.directory / "output"
        with self.assertRaisesRegex(ValueError, "changed after reading"):
            save_artifacts(self.pipelines["legacy"], destination, train_csv=self.train_csv, expected_train_sha256="0" * 64)
        self.assertFalse(destination.exists())
        input_path = self.directory / "train.csv"
        shutil.copyfile(self.train_csv, input_path)
        original_dump = joblib.dump
        def mutate_input(payload, path, **kwargs):
            result = original_dump(payload, path, **kwargs)
            with input_path.open("a") as stream:
                stream.write("\n")
            return result
        with patch("src.artifacts.joblib.dump", side_effect=mutate_input), self.assertRaisesRegex(ValueError, "changed while writing"):
            save_artifacts(self.pipelines["legacy"], destination, train_csv=input_path)
        self.assertFalse(destination.exists())

    def test_csv_and_json_corruption_are_detected_before_unpickling(self) -> None:
        for filename in ("oof_predictions.csv", "selected_features.json", "training_report.json", "model.joblib"):
            with self.subTest(filename=filename):
                destination = self.directory / filename.replace(".", "-")
                shutil.copytree(self.bundles["legacy"], destination)
                with (destination / filename).open("ab") as stream:
                    stream.write(b"corrupt")
                with patch("src.artifacts.joblib.load") as loader, self.assertRaisesRegex(ValueError, "SHA-256"):
                    load_artifacts(destination)
                loader.assert_not_called()

    def test_bad_json_types_duplicate_keys_and_manifest_paths_fail_cleanly(self) -> None:
        destination = self.clone_bundle()
        path = destination / "manifest.json"
        original = path.read_text()
        for content, message in (("[]", "JSON object"), ('{"artifact_version":2,"artifact_version":2}', "Duplicate JSON key")):
            path.write_text(content)
            with self.assertRaisesRegex(ValueError, message):
                load_artifacts(destination)
        manifest = json.loads(original)
        manifest["files"]["../outside"] = {"sha256": "0" * 64, "size_bytes": 0}
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "unsafe artifact filename"):
            load_artifacts(destination)

    def test_bad_report_shape_and_dependencies_fail_before_unpickling(self) -> None:
        destination = self.clone_bundle()
        path = destination / "training_report.json"
        original = json.loads(path.read_text())
        for report, message in (([], "JSON object"), ({**original, "dependencies": []}, "dependencies"), ({**original, "config": None}, "config")):
            path.write_text(json.dumps(report))
            refresh_manifest(destination, path.name)
            with patch("src.artifacts.joblib.load") as loader, self.assertRaisesRegex(ValueError, message):
                load_artifacts(destination)
            loader.assert_not_called()

    def test_old_version_has_retrain_or_prior_package_guidance(self) -> None:
        destination = self.directory / "version-one"
        destination.mkdir()
        (destination / "training_report.json").write_text('{"artifact_version":1}')
        with self.assertRaisesRegex(ValueError, "Retrain.*prior package"):
            load_artifacts(destination)

    def test_sklearn_version_mismatch_prevents_unpickling(self) -> None:
        destination = self.clone_bundle()
        path = destination / "training_report.json"
        report = json.loads(path.read_text())
        report["dependencies"]["scikit-learn"] = "0.0.0"
        path.write_text(json.dumps(report))
        refresh_manifest(destination, path.name)
        with patch("src.artifacts.joblib.load") as loader, self.assertRaisesRegex(RuntimeError, "version mismatch"):
            load_artifacts(destination)
        loader.assert_not_called()

    def test_corrupt_binary_with_updated_checksums_has_clear_error(self) -> None:
        destination = self.clone_bundle()
        (destination / "model.joblib").write_bytes(b"this is not a serialized model")
        refresh_model_digest(destination)
        with self.assertRaisesRegex(ValueError, "deserialize model.joblib"):
            load_artifacts(destination)

    def test_cross_file_metadata_mismatch_is_rejected(self) -> None:
        destination = self.clone_bundle()
        payload = joblib.load(destination / "model.joblib")
        payload["dependencies"] = {**payload["dependencies"], "numpy": "different"}
        joblib.dump(payload, destination / "model.joblib", compress=3)
        refresh_model_digest(destination)
        with self.assertRaisesRegex(ValueError, "Dependency metadata disagrees"):
            load_artifacts(destination)

    def test_missing_fold_in_binary_is_rejected(self) -> None:
        destination = self.clone_bundle()
        payload = joblib.load(destination / "model.joblib")
        payload["pipeline"].ensemble_.fold_models_[0].pop()
        joblib.dump(payload, destination / "model.joblib", compress=3)
        refresh_model_digest(destination)
        with self.assertRaisesRegex(ValueError, "missing one or more fitted fold models"):
            load_artifacts(destination)

    def test_symlink_destination_and_symlink_artifact_are_rejected(self) -> None:
        target = self.directory / "real"
        target.mkdir()
        link = self.directory / "linked"
        try:
            link.symlink_to(target, target_is_directory=True)
        except (NotImplementedError, OSError):
            self.skipTest("Creating symbolic links is unavailable.")
        with self.assertRaises(FileExistsError):
            with artifact_directory(link):
                self.fail("Symlink destination must be rejected.")
        destination = self.clone_bundle()
        model_path = destination / "model.joblib"
        model_path.unlink()
        model_path.symlink_to(self.bundles["legacy"] / "model.joblib")
        with self.assertRaisesRegex(ValueError, "regular artifact file"):
            load_artifacts(destination)


if __name__ == "__main__":
    unittest.main()
