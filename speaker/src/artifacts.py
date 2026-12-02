"""Versioned artifact integrity and independent split/label consistency checks."""

from __future__ import annotations

import math
import re
from pathlib import Path, PurePosixPath
from typing import Any

from .config import NORMALIZATION_NAME, SCHEMA_VERSION
from .io_utils import read_input_csv, read_json, sha256_file, validate_row_identity, write_json

MANIFEST_NAME = "artifact_manifest.json"
ARTIFACT_KINDS = {"preprocessed", "checkpoint"}


def validate_classes(classes: Any) -> list[str | int | float | bool]:
    """Require unique, homogeneous, finite labels in LabelEncoder sort order."""
    if not isinstance(classes, list) or not classes:
        raise ValueError("classes must be a nonempty JSON list.")
    families = set()
    for value in classes:
        if isinstance(value, bool):
            families.add("bool")
        elif isinstance(value, str):
            families.add("str")
        elif isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Class labels must be finite.")
            families.add("number")
        else:
            raise ValueError("Class labels must be strings, booleans or finite numbers.")
    if len(families) != 1:
        raise ValueError("Class labels must not mix strings, booleans and numbers.")
    if len(set(classes)) != len(classes):
        raise ValueError("Class labels must be unique.")
    if classes != sorted(classes):
        raise ValueError("Class mapping must preserve the original LabelEncoder sorted order.")
    return classes.copy()


def validate_preprocessing_config(config: Any) -> dict[str, Any]:
    """Validate v2 semantics; do not assume older artifacts were group-safe."""
    if not isinstance(config, dict) or type(config.get("schema_version")) is not int or config["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Preprocessing schema v2 is required. Rerun preprocess.py with this version.")
    if config.get("normalization") != NORMALIZATION_NAME:
        raise ValueError("Unsupported text normalization.")
    for name in ("pretrained_model", "sep_token"):
        if not isinstance(config.get(name), str) or not config[name].strip():
            raise ValueError(f"preprocessing.{name} must be a nonempty string.")
    if config.get("revision") is not None and (not isinstance(config["revision"], str) or not config["revision"].strip()):
        raise ValueError("revision must be null or a nonempty string.")
    if type(config.get("include_dialogue_id")) is not bool:
        raise ValueError("include_dialogue_id must be explicitly stored as true/false.")
    if config.get("split_strategy") not in {"group", "row"}:
        raise ValueError("split_strategy must be group or row.")
    seed = config.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32 - 1].")
    fraction = config.get("validation_size")
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction < 1:
        raise ValueError("validation_size must be a finite fraction in (0, 1).")
    candidates = config.get("split_candidates")
    if type(candidates) is not int or not 1 <= candidates <= 10000:
        raise ValueError("split_candidates must be an integer in [1, 10000].")
    rows = config.get("test_rows")
    if rows is not None and (type(rows) is not int or rows < 1):
        raise ValueError("test_rows must be null or a positive integer.")
    return config


def _artifact_files(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise ValueError(f"Artifact directory does not exist: {directory}")
    result: dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Artifact directories must not contain symbolic links: {path}")
        if path.is_file() and path.relative_to(directory).as_posix() != MANIFEST_NAME:
            result[path.relative_to(directory).as_posix()] = path
    return result


def write_manifest(directory: str | Path, kind: str) -> dict[str, Any]:
    """Record final bytes for one complete artifact directory.

    Args:
        directory: Directory whose writes have finished.
        kind: preprocessed or checkpoint.

    Returns:
        The manifest written last. Hashes detect accidental mixing/corruption;
        this is not a digital signature or an authenticity guarantee.
    """
    if kind not in ARTIFACT_KINDS:
        raise ValueError(f"Unsupported artifact kind: {kind}")
    root = Path(directory).resolve()
    files = _artifact_files(root)
    if not files:
        raise ValueError("Cannot finalize an empty artifact directory.")
    manifest = {
        "manifest_version": 1,
        "artifact_kind": kind,
        "schema_version": SCHEMA_VERSION,
        "files": {name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size} for name, path in files.items()},
    }
    write_json(root / MANIFEST_NAME, manifest)
    return manifest


def verify_manifest(directory: str | Path, expected_kind: str) -> dict[str, Any]:
    """Reject incomplete/mixed artifacts and verify every listed relative file."""
    if expected_kind not in ARTIFACT_KINDS:
        raise ValueError(f"Unsupported artifact kind: {expected_kind}")
    root = Path(directory).expanduser().resolve()
    if not (root / MANIFEST_NAME).is_file():
        raise ValueError(f"Missing {MANIFEST_NAME}: incomplete or v1 artifact; rerun preprocessing/training.")
    manifest = read_json(root / MANIFEST_NAME)
    if not isinstance(manifest, dict) or type(manifest.get("manifest_version")) is not int or manifest["manifest_version"] != 1:
        raise ValueError("Unsupported artifact manifest version.")
    if manifest.get("artifact_kind") != expected_kind or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Artifact kind/schema does not match this operation; regenerate with v2.")
    entries = manifest.get("files")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Artifact manifest must list its files.")
    for name, record in entries.items():
        if not isinstance(name, str) or not name or "\\" in name or ":" in name:
            raise ValueError("Invalid manifest relative filename.")
        relative = PurePosixPath(name)
        if relative.is_absolute() or any(piece in {"", ".", ".."} for piece in name.split("/")) or name == MANIFEST_NAME:
            raise ValueError("Manifest filenames must stay inside the artifact directory.")
        if not isinstance(record, dict) or type(record.get("size_bytes")) is not int or record["size_bytes"] < 0:
            raise ValueError(f"Invalid manifest byte count: {name}")
        if not isinstance(record.get("sha256"), str) or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None:
            raise ValueError(f"Invalid manifest digest: {name}")
    actual_files = _artifact_files(root)
    if set(entries) != set(actual_files):
        missing = sorted(set(entries) - set(actual_files))
        extra = sorted(set(actual_files) - set(entries))
        raise ValueError(f"Artifact file set changed. Missing={missing}; unexpected={extra}.")
    for name, path in actual_files.items():
        record = entries[name]
        if path.stat().st_size != record["size_bytes"] or sha256_file(path) != record["sha256"]:
            raise ValueError(f"Artifact integrity mismatch: {name}. Do not mix or edit generated files.")
    return manifest


def validate_preprocessed(directory: str | Path) -> dict[str, Any]:
    """Check hashes, original-row correspondence and dialogue isolation again.

    Returns:
        Validated configuration, classes, data frames, row indices, groups,
        split report and manifest for training. No ML model is imported.
    """
    import pandas as pd

    from .splitting import audit_split

    root = Path(directory).expanduser().resolve()
    manifest = verify_manifest(root, "preprocessed")
    required = {
        "preprocessing.json", "labels.json", "train_full.csv", "train.csv", "validation.csv",
        "split_indices.json", "group_ids.json", "split_report.json", "preprocessing_report.json",
    }
    if not required.issubset(manifest["files"]):
        raise ValueError(f"Missing required preprocessing artifacts: {sorted(required - set(manifest['files']))}")
    config = validate_preprocessing_config(read_json(root / "preprocessing.json"))
    label_document = read_json(root / "labels.json")
    classes = validate_classes(label_document.get("classes") if isinstance(label_document, dict) else None)
    full = read_input_csv(root / "train_full.csv")
    train = read_input_csv(root / "train.csv")
    validation = read_input_csv(root / "validation.csv")
    for name, frame in (("train_full", full), ("train", train), ("validation", validation)):
        if frame.empty or list(frame.columns) != ["PP_SEN", "labels"]:
            raise ValueError(f"{name} must be nonempty and have exactly PP_SEN,labels columns.")
        if any(not isinstance(text, str) for text in frame["PP_SEN"]):
            raise ValueError(f"{name} contains missing or nonstring text.")
    indices = read_json(root / "split_indices.json")
    group_document = read_json(root / "group_ids.json")
    groups = group_document.get("groups") if isinstance(group_document, dict) else None
    if not isinstance(groups, list):
        raise ValueError("group_ids.json must contain the original ordered group list.")
    audit = audit_split(full, groups, indices, require_disjoint=config["split_strategy"] == "group")
    if set(full["labels"].tolist()) != set(range(len(classes))):
        raise ValueError("labels.json does not match the encoded source classes.")
    for name, frame in (("train", train), ("validation", validation)):
        expected = full.iloc[indices[name]].reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(frame, expected, check_dtype=True, check_exact=True)
        except AssertionError as exc:
            raise ValueError(f"{name}.csv does not match its recorded original source rows.") from exc
    report = read_json(root / "split_report.json")
    if not isinstance(report, dict) or report.get("strategy") != config["split_strategy"]:
        raise ValueError("Split report strategy differs from preprocessing configuration.")
    if any(report.get(key) != value for key, value in audit.items()):
        raise ValueError("Stored split report does not match the independently audited partition.")
    if report.get("seed") != config["seed"] or report.get("requested_validation_fraction") != config["validation_size"]:
        raise ValueError("Split report seed/fraction differs from preprocessing configuration.")
    if config["split_strategy"] == "group" and report.get("candidates_evaluated") != config["split_candidates"]:
        raise ValueError("Split candidate budget differs from saved configuration.")
    has_test = config["test_rows"] is not None
    if has_test != ("test.csv" in manifest["files"]) or has_test != ("test_rows.json" in manifest["files"]):
        raise ValueError("Optional test artifacts do not agree with preprocessing configuration.")
    if has_test:
        test = read_input_csv(root / "test.csv")
        identity = validate_row_identity(read_json(root / "test_rows.json"))
        if list(test.columns) != ["PP_SEN"] or len(test) != config["test_rows"] or len(test) != identity["count"]:
            raise ValueError("Test rows/columns disagree with saved metadata.")
        if any(not isinstance(text, str) for text in test["PP_SEN"]):
            raise ValueError("Processed test contains missing or nonstring text.")
    return {
        "config": config, "classes": classes, "train": train, "validation": validation,
        "full_train": full, "indices": indices, "groups": groups, "split_report": report,
        "manifest": manifest,
    }
