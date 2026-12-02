"""Publish complete inference bundles and validate their integrity before loading."""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd

from .pipeline import TCPipeline
from .config import TrainingConfig
from .utils import dependency_versions, sha256_file, write_json


ARTIFACT_VERSION = 2
LOGGER = logging.getLogger(__name__)
_REQUIRED_FILES = {"model.joblib", "training_report.json", "selected_features.json", "oof_predictions.csv"}
_REQUIRED_PACKAGES = {"python", "numpy", "pandas", "scipy", "scikit-learn", "joblib"}
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_IMPORTANCE_NAME = re.compile(r"feature_importance(?:_fold_[0-9]+)?\.csv\Z")


def _version(value: Any, context: str) -> None:
    """Require the current format instead of guessing how to migrate models."""
    if type(value) is not int or value != ARTIFACT_VERSION:
        raise ValueError(
            f"Unsupported TC artifact version in {context}: {value!r}; expected "
            f"{ARTIFACT_VERSION}. Retrain with this package or load the artifact "
            "with the prior package that created it."
        )


def _digest(value: Any, context: str) -> str:
    """Validate a SHA-256 representation before comparing file contents."""
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise ValueError(f"Invalid SHA-256 digest for {context}.")
    return value


def _names(value: Any, context: str) -> list[str]:
    """Require a nonempty, unambiguous feature-name list."""
    if (
        not isinstance(value, list) or not value
        or any(not isinstance(name, str) or not name for name in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{context} must be a nonempty list of unique feature names.")
    return value


def _dependencies(value: Any) -> dict[str, str | None]:
    """Validate environment metadata without trusting arbitrary JSON shapes."""
    if not isinstance(value, dict) or not _REQUIRED_PACKAGES.issubset(value):
        raise ValueError("Artifact dependencies must contain all required package versions.")
    for name, version in value.items():
        if not isinstance(name, str) or (version is not None and (not isinstance(version, str) or not version)):
            raise ValueError("Artifact dependency names and versions have invalid types.")
    if any(not value[name] for name in _REQUIRED_PACKAGES):
        raise ValueError("Required artifact dependency versions must not be empty.")
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON keys, which would otherwise hide conflicting metadata."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}.")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    """Reject JSON's nonstandard NaN/infinity tokens."""
    raise ValueError(f"Nonfinite JSON constant is not permitted: {value}.")


def _read_json(path: Path, context: str) -> dict[str, Any]:
    """Read a bounded, strict JSON object with clear malformed-file errors."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing regular artifact file: {path.name}.")
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError(f"Artifact JSON exceeds the 32 MiB metadata limit: {path.name}.")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"Invalid {context}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object.")
    return value


def _check_destination(destination: Path) -> None:
    """Permit only a new path or an existing, empty real directory."""
    if destination.is_symlink() or (
        destination.exists()
        and (not destination.is_dir() or any(destination.iterdir()))
    ):
        raise FileExistsError(f"Use a new or empty, nonsymlink output directory: {destination}")


def _selection_document(pipeline: TCPipeline) -> dict[str, Any]:
    """Distinguish informational fold unions from actual shared model inputs."""
    selected = list(_names(getattr(pipeline, "selected_features_", None), "selected_features_"))
    by_fold = getattr(pipeline, "selected_features_by_fold_", None)
    per_fold = by_fold is not None
    result: dict[str, Any] = {
        "schema_version": ARTIFACT_VERSION,
        "scope": "per-fold" if per_fold else "shared",
        "selected_features": selected,
        "union_is_informational": per_fold,
    }
    if per_fold:
        if not isinstance(by_fold, list) or len(by_fold) != pipeline.config.cv:
            raise ValueError("selected_features_by_fold_ must contain one feature list per fold.")
        result["selected_features_by_fold"] = [list(_names(names, "Fold selected features")) for names in by_fold]
        if set(selected) != {name for names in by_fold for name in names}:
            raise ValueError("selected_features_ does not match the union of fold-specific selections.")
    return result


def _inference_copy(pipeline: TCPipeline) -> TCPipeline:
    """Drop training-only arrays without copying fitted trees or mutating the caller."""
    snapshot = copy.copy(pipeline)
    snapshot.ensemble_ = copy.copy(pipeline.ensemble_)
    for name in ("oof_frame_", "training_mask_"):
        snapshot.__dict__.pop(name, None)
    for name in ("oof_predictions_", "fold_details_", "training_mask_"):
        snapshot.ensemble_.__dict__.pop(name, None)
    return snapshot


def _metadata(report: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any]:
    """Create the metadata embedded inside the binary for cross-file checks."""
    return {
        "config": report["config"],
        "training_input": report["training_input"],
        "input_features": report["input_features"],
        "selection": selection,
    }


def _validate_report(report: dict[str, Any], *, model_digest_required: bool = True) -> None:
    """Check fields used by loading before accessing nested metadata."""
    _version(report.get("artifact_version"), "training report")
    _dependencies(report.get("dependencies"))
    if model_digest_required:
        _digest(report.get("model_sha256"), "model.joblib")
    if not isinstance(report.get("config"), dict):
        raise ValueError("Training report config must be a JSON object.")
    try:
        validated_config = TrainingConfig(**report["config"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid training report config: {exc}") from exc
    if validated_config.to_dict() != report["config"]:
        raise ValueError("Training report config must contain every resolved configuration field.")
    provenance = report.get("training_input")
    if not isinstance(provenance, dict) or not isinstance(provenance.get("filename"), str) or not provenance["filename"]:
        raise ValueError("Training input provenance must include a filename and SHA-256 digest.")
    _digest(provenance.get("sha256"), "training input")
    _names(report.get("input_features"), "Training report input_features")
    _names(report.get("selected_features"), "Training report selected_features")
    for name in ("rows_input", "rows_used", "fold_model_count"):
        if type(report.get(name)) is not int or report[name] < 1:
            raise ValueError(f"Training report {name} must be a positive integer.")
    if report["rows_used"] > report["rows_input"]:
        raise ValueError("Training report rows_used cannot exceed rows_input.")


def _publish(bundle: Path, destination: Path) -> None:
    """Rename a complete same-filesystem bundle, preserving prior files on failure."""
    _check_destination(destination)
    if os.name == "nt" and destination.exists():
        # Windows cannot replace an existing directory. Remove only the verified
        # empty directory at commit time, restoring it if publication fails.
        destination.rmdir()
        try:
            os.rename(bundle, destination)
        except BaseException:
            destination.mkdir(exist_ok=True)
            raise
    else:
        # POSIX rename replaces an empty directory atomically and refuses a
        # nonempty one, including if another writer populated it after checking.
        os.rename(bundle, destination)


@contextmanager
def artifact_directory(output_dir: str | Path) -> Iterator[Path]:
    """Yield a private staging directory and publish it only on clean exit.

    Args:
        output_dir: Absent or empty output directory that must not be a symlink.

    Yields:
        A temporary directory on the same filesystem as the destination.

    Raises:
        FileExistsError: The destination is occupied before or during the work.
        OSError: Directory creation or final publication fails.

    Notes:
        An exception in the caller removes staging and leaves a preexisting
        empty destination untouched. On POSIX publication is one atomic rename;
        Windows removes an empty destination only at commit and restores it if
        the rename fails. The yielded path is no longer valid after clean exit.
    """
    destination = Path(os.path.abspath(os.fspath(output_dir)))
    _check_destination(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}.staging-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        yield bundle
        _publish(bundle, destination)


def save_artifacts(
    pipeline: TCPipeline,
    output_dir: str | Path,
    *,
    train_csv: str | Path,
    expected_train_sha256: str | None = None,
) -> dict[str, Any]:
    """Publish a complete, checksummed version-2 inference bundle.

    Args:
        pipeline: Fitted training pipeline that still has its OOF diagnostics.
        output_dir: Absent or empty destination; existing files are never replaced.
        train_csv: Training CSV whose checksum identifies the input bytes.
        expected_train_sha256: Input checksum captured before reading/training.

    Returns:
        The published training report, including the model checksum.

    Raises:
        FileExistsError: The output is occupied or is a symbolic link.
        ValueError: Training metadata is invalid or input bytes changed.
        OSError: Serialization or publication failed; no partial bundle is exposed.

    Notes:
        All files are written in a sibling temporary directory before one final
        rename. The serialized model omits the training dataframe and redundant
        OOF/row-membership arrays; diagnostics remain in their dedicated CSV.
        The caller's fitted object and arrays are not modified. Loaded models
        are intended for prediction; resaving requires the training diagnostics.
    """
    if not isinstance(pipeline, TCPipeline) or not isinstance(getattr(pipeline, "report_", None), dict):
        raise ValueError("Cannot save an unfitted TCPipeline.")
    if not hasattr(pipeline, "ensemble_") or not isinstance(getattr(pipeline, "oof_frame_", None), pd.DataFrame):
        raise ValueError("Saving requires the fitted training pipeline and its OOF dataframe.")
    if pipeline.oof_frame_.empty:
        raise ValueError("Cannot save empty OOF diagnostics.")
    destination = Path(os.path.abspath(os.fspath(output_dir)))
    _check_destination(destination)
    training_digest = sha256_file(train_csv)
    if expected_train_sha256 is not None:
        _digest(expected_train_sha256, "expected training input")
        if training_digest != expected_train_sha256:
            raise ValueError("Training CSV changed after reading; refusing incorrect input provenance.")
    selection = _selection_document(pipeline)
    versions = _dependencies(dependency_versions())
    report = dict(pipeline.report_)
    report.update({
        "artifact_version": ARTIFACT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dependencies": versions,
        "training_input": {"filename": Path(train_csv).name, "sha256": training_digest},
        "selected_features": selection["selected_features"],
        "selection_scope": selection["scope"],
        "model_training_arrays_omitted": ["oof_frame_", "training_mask_", "oof_predictions_", "fold_details_"],
        "training_diagnostics_file": "oof_predictions.csv",
    })
    if "selected_features_by_fold" in selection:
        report["selected_features_by_fold"] = selection["selected_features_by_fold"]
    source = Path(__file__).resolve().parents[1] / "source_reference" / "dacon_TC_actual_code.txt"
    if source.is_file():
        report["source_export_sha256"] = sha256_file(source)
    _validate_report(report, model_digest_required=False)
    with artifact_directory(destination) as bundle:
        snapshot = _inference_copy(pipeline)
        _validate_model(snapshot, report, selection)
        payload = {
            "artifact_version": ARTIFACT_VERSION,
            "pipeline": snapshot,
            "dependencies": versions,
            "metadata": _metadata(report, selection),
        }
        joblib.dump(payload, bundle / "model.joblib", compress=3)
        report["model_sha256"] = sha256_file(bundle / "model.joblib")
        _validate_report(report)
        write_json(bundle / "selected_features.json", selection)
        pipeline.oof_frame_.to_csv(bundle / "oof_predictions.csv", index=False)
        selector = getattr(pipeline, "selector_", None)
        if selector is not None:
            selector.importance_.to_csv(bundle / "feature_importance.csv", index=False)
        else:
            for index, fold in enumerate(getattr(pipeline.ensemble_, "fold_bundles_", []), start=1):
                fold_selector = getattr(fold.preprocessor, "selector_", None)
                if fold_selector is not None:
                    fold_selector.importance_.to_csv(bundle / f"feature_importance_fold_{index:02d}.csv", index=False)
        write_json(bundle / "training_report.json", report)
        files = {
            path.name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
            for path in sorted(bundle.iterdir())
        }
        write_json(bundle / "manifest.json", {"artifact_version": ARTIFACT_VERSION, "files": files})
        if sha256_file(train_csv) != training_digest:
            raise ValueError("Training CSV changed while writing artifacts; publication was cancelled.")
    return report


def _verify_manifest(directory: Path) -> dict[str, Any]:
    """Validate every declared file before deserializing the executable pickle."""
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        report_path = directory / "training_report.json"
        if report_path.is_file():
            old_report = _read_json(report_path, "training report")
            _version(old_report.get("artifact_version"), "training report")
        raise ValueError("Incomplete TC artifact bundle: manifest.json is required.")
    manifest = _read_json(manifest_path, "artifact manifest")
    _version(manifest.get("artifact_version"), "manifest")
    files = manifest.get("files")
    if not isinstance(files, dict) or not _REQUIRED_FILES.issubset(files):
        raise ValueError("Artifact manifest is missing required model, report, feature, or OOF files.")
    for name, information in files.items():
        if not isinstance(name, str) or (name not in _REQUIRED_FILES and _IMPORTANCE_NAME.fullmatch(name) is None):
            raise ValueError(f"Unsupported or unsafe artifact filename in manifest: {name!r}.")
        if not isinstance(information, dict):
            raise ValueError(f"Manifest metadata for {name} must be an object.")
        expected = _digest(information.get("sha256"), name)
        size = information.get("size_bytes")
        if type(size) is not int or size < 0:
            raise ValueError(f"Manifest size_bytes for {name} must be a nonnegative integer.")
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing regular artifact file: {name}.")
        if path.stat().st_size != size or sha256_file(path) != expected:
            raise ValueError(f"Artifact SHA-256 or size mismatch: {name}.")
    return files


def _validate_model(pipeline: Any, report: dict[str, Any], selection: dict[str, Any]) -> TCPipeline:
    """Check configuration, feature layout and fold counts after deserialization."""
    if not isinstance(pipeline, TCPipeline) or not hasattr(pipeline, "ensemble_"):
        raise ValueError("Model payload does not contain a fitted TCPipeline.")
    if not isinstance(getattr(pipeline, "config", None), TrainingConfig):
        raise ValueError("Model payload is missing its validated TrainingConfig.")
    try:
        actual_config = pipeline.config.to_dict()
        actual_selection = _selection_document(pipeline)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid model configuration or feature schema: {exc}") from exc
    if actual_config != report["config"] or actual_selection != selection:
        raise ValueError("Model configuration or selected features disagree with artifact metadata.")
    ensemble = pipeline.ensemble_
    names = _names(getattr(ensemble, "estimator_names_", None), "Base estimator names")
    if names != report.get("base_estimator_order"):
        raise ValueError("Base estimator order disagrees with the training report.")
    meta = getattr(ensemble, "meta_model_", None)
    if meta is None or getattr(meta, "n_features_in_", None) != len(names):
        raise ValueError("Model payload is missing the fitted stacking meta-regressor.")
    try:
        coefficients = np.asarray(getattr(meta, "coef_", []), dtype=np.float64)
        intercept = np.asarray(getattr(meta, "intercept_", np.nan), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Model stacking parameters must be numeric.") from exc
    if coefficients.shape != (len(names),) or not np.isfinite(coefficients).all():
        raise ValueError("Model stacking coefficients must be finite and match the base estimators.")
    if intercept.shape != () or not np.isfinite(intercept):
        raise ValueError("Model stacking intercept must be a finite scalar.")
    cv = pipeline.config.cv
    bundles = getattr(ensemble, "fold_bundles_", None)
    if (bundles is not None) != (pipeline.config.cv_mode == "fold-local"):
        raise ValueError("Model fold structure disagrees with the configured CV mode.")
    if bundles is not None:
        if not isinstance(bundles, list) or len(bundles) != cv:
            raise ValueError("Model fold bundle count disagrees with its configuration.")
        actual_by_fold = []
        model_count = 0
        for bundle in bundles:
            preprocessor = getattr(bundle, "preprocessor", None)
            estimators = getattr(bundle, "estimators", None)
            selected = _names(getattr(preprocessor, "selected_features_", None), "Fold feature names")
            if not isinstance(estimators, list) or len(estimators) != len(names):
                raise ValueError("A fold is missing fitted base estimators.")
            if getattr(getattr(preprocessor, "scaler_", None), "n_features_in_", None) != len(selected):
                raise ValueError("A fold is missing its fitted feature scaler.")
            if getattr(getattr(preprocessor, "engineer_", None), "input_features_", None) != report["input_features"]:
                raise ValueError("A fold's raw feature schema disagrees with the training report.")
            if any(not callable(getattr(model, "predict", None)) or getattr(model, "n_features_in_", None) != len(selected) for model in estimators):
                raise ValueError("A fold contains an unfitted or incompatible base estimator.")
            actual_by_fold.append(selected)
            model_count += len(estimators)
        if actual_by_fold != selection.get("selected_features_by_fold"):
            raise ValueError("Fold-specific feature selections disagree with saved metadata.")
    else:
        folds = getattr(ensemble, "fold_models_", None)
        if not isinstance(folds, list) or len(folds) != len(names) or any(not isinstance(group, list) or len(group) != cv for group in folds):
            raise ValueError("Model payload is missing one or more fitted fold models.")
        selected = selection["selected_features"]
        if getattr(getattr(pipeline, "scaler_", None), "n_features_in_", None) != len(selected):
            raise ValueError("Model payload is missing its fitted shared scaler.")
        if getattr(getattr(pipeline, "engineer_", None), "input_features_", None) != report["input_features"]:
            raise ValueError("Model raw feature schema disagrees with the training report.")
        if any(not callable(getattr(model, "predict", None)) or getattr(model, "n_features_in_", None) != len(selected) for group in folds for model in group):
            raise ValueError("Model payload contains an unfitted or incompatible fold estimator.")
        model_count = sum(len(group) for group in folds)
    if model_count != report["fold_model_count"]:
        raise ValueError("Stored fold model count disagrees with the training report.")
    return pipeline


def load_artifacts(model_dir: str | Path) -> TCPipeline:
    """Load a trusted version-2 inference bundle after integrity checks.

    Args:
        model_dir: Complete directory produced by this package's ``train.py``.

    Returns:
        A pipeline ready to predict, without redundant training/OOF arrays.

    Raises:
        ValueError: Files, checksums, metadata, or model structure are invalid.
        RuntimeError: scikit-learn differs from the training environment.

    Notes:
        Joblib uses pickle and can execute code. Only load artifacts you created
        or otherwise trust. Checksums detect accidental changes, not authenticity.
        Version 1 is deliberately rejected; use the original package or retrain.
    """
    directory = Path(model_dir)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Model directory must be a real directory containing a complete TC bundle.")
    files = _verify_manifest(directory)
    report = _read_json(directory / "training_report.json", "training report")
    _validate_report(report)
    if report["model_sha256"] != files["model.joblib"]["sha256"]:
        raise ValueError("Model SHA-256 differs between manifest and training report.")
    selection = _read_json(directory / "selected_features.json", "selected feature metadata")
    _version(selection.get("schema_version"), "selected feature metadata")
    if selection.get("selected_features") != report["selected_features"]:
        raise ValueError("Selected feature metadata disagrees with the training report.")
    if selection.get("scope") == "per-fold" and selection.get("selected_features_by_fold") != report.get("selected_features_by_fold"):
        raise ValueError("Fold feature metadata disagrees with the training report.")
    trained_versions = _dependencies(report["dependencies"])
    current_versions = _dependencies(dependency_versions())
    if trained_versions["scikit-learn"] != current_versions["scikit-learn"]:
        raise RuntimeError(
            f"scikit-learn version mismatch: trained={trained_versions['scikit-learn']}, "
            f"current={current_versions['scikit-learn']}. Use the training environment."
        )
    for name in ("python", "numpy", "pandas", "scipy", "joblib"):
        if trained_versions[name] != current_versions[name]:
            LOGGER.warning("Dependency differs: %s trained=%s current=%s", name, trained_versions[name], current_versions[name])
    try:
        payload = joblib.load(directory / "model.joblib")
    except Exception as exc:
        raise ValueError(f"Could not deserialize model.joblib; the artifact is corrupt or incompatible: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Model payload must be a dictionary.")
    _version(payload.get("artifact_version"), "model payload")
    if payload.get("dependencies") != trained_versions:
        raise ValueError("Dependency metadata disagrees between the binary and training report.")
    if payload.get("metadata") != _metadata(report, selection):
        raise ValueError("Binary model metadata disagrees with the training report or feature file.")
    return _validate_model(payload.get("pipeline"), report, selection)
