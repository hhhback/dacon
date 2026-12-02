"""Validated CSV input and staged Parquet/JSON output for the EDA workflow."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import importlib.util
from itertools import chain
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Literal
import warnings

import pandas as pd

ID_DTYPE_POLICIES = ("infer", "string")


class OutputCommitError(OSError):
    """One result was committed before a later result failed to commit."""


def _validate_header(source: Path, encoding: str) -> None:
    """Reject ambiguous raw headers before pandas can rename their columns."""
    try:
        with source.open("r", encoding=encoding, newline="") as handle:
            first_line = next((line for line in handle if line.strip()), None)
            if first_line is None:
                raise ValueError(f"CSV has no header (empty or whitespace-only file): {source}")
            reader = csv.reader(chain([first_line], handle), strict=True)
            header = next(reader)
    except csv.Error as error:
        raise ValueError(f"Malformed CSV header in {source}: {error}") from error
    # pandas removes a leading UTF-8 BOM even when encoding='utf-8'.
    if header:
        header[0] = header[0].removeprefix("\ufeff")
    empty = [index + 1 for index, value in enumerate(header) if not value.strip()]
    duplicates = [name for name, count in Counter(header).items() if count > 1]
    if empty:
        raise ValueError(f"CSV {source} has empty header names at columns {empty}.")
    if duplicates:
        raise ValueError(f"CSV {source} has duplicate header names: {duplicates!r}")


def read_csv(
    path: str | Path,
    encoding: str = "utf-8",
    id_dtype: Literal["infer", "string"] = "infer",
) -> pd.DataFrame:
    """Read a CSV with explicit error handling and optional string ID types.

    Args:
        path: Input CSV file. A header-only CSV is valid and has zero rows.
        encoding: Input text encoding.
        id_dtype: 'infer' preserves the notebook's pandas dtype inference.
            'string' preserves numeric-looking ID leading zeros. Default
            missing-value recognition remains unchanged in both modes.

    Returns:
        Loaded rows without ID normalization or missing-value imputation.

    Raises:
        ValueError: Headers are ambiguous, parsing fails or policy is invalid.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"CSV file not found: {source}")
    if id_dtype not in ID_DTYPE_POLICIES:
        raise ValueError(f"id_dtype must be one of {ID_DTYPE_POLICIES}, got {id_dtype!r}")
    try:
        _validate_header(source, encoding)
        dtypes = {"User-ID": "string", "Book-ID": "string"} if id_dtype == "string" else None
        # index_col=False prevents surplus fields becoming an inferred index.
        # Treat its truncation warning as an error instead of discarding data.
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.ParserWarning)
            return pd.read_csv(source, encoding=encoding, dtype=dtypes, index_col=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, pd.errors.ParserWarning) as error:
        raise ValueError(f"Cannot parse CSV {source}: {error}") from error
    except (UnicodeError, LookupError) as error:
        raise ValueError(f"Cannot decode CSV {source} with encoding={encoding!r}: {error}") from error


def _same_file(first: Path, second: Path) -> bool:
    """Compare normalized paths and existing-file identities, including links."""
    if first.resolve() == second.resolve():
        return True
    try:
        return first.samefile(second)
    except FileNotFoundError:
        return False


def check_output_paths(inputs: list[Path], outputs: list[Path], overwrite: bool) -> None:
    """Reject input/output aliases, nested result paths and invalid destinations.

    Existing hard links are compared by file identity. Output symlinks are
    refused explicitly, including broken ones; parent directory symlinks are
    resolved when checking whether an output aliases an input.
    """
    sources = [Path(path).expanduser() for path in inputs]
    targets = [Path(path).expanduser() for path in outputs]
    for index, source in enumerate(sources):
        for other in sources[index + 1:]:
            if _same_file(source, other):
                raise ValueError(f"Train and test paths refer to the same file: {source}, {other}")
    for index, target in enumerate(targets):
        for source in sources:
            if _same_file(target, source):
                raise ValueError(f"An output path would overwrite an input CSV: {target}")
        for other in targets[index + 1:]:
            if _same_file(target, other):
                raise ValueError("Parquet and report paths must identify different files.")
            left, right = target.resolve(), other.resolve()
            if left in right.parents or right in left.parents:
                raise ValueError("One output file cannot be the parent directory of another output.")
        if target.is_symlink():
            raise ValueError(f"Output path is a symlink; use a regular destination file: {target}")
        if target.exists() and not target.is_file():
            raise ValueError(f"Output path is not a regular file: {target}")
        for ancestor in target.parents:
            if ancestor.exists() and not ancestor.is_dir():
                raise ValueError(f"Output parent is not a directory: {ancestor}")
            if ancestor.is_symlink() and not ancestor.exists():
                raise ValueError(f"Output parent is a broken symlink: {ancestor}")
        if target.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {target}. Use --overwrite to replace it.")


def input_metadata(path: Path, hash_input: bool = False) -> dict[str, Any]:
    """Record file identity and optionally hash bytes with bounded memory.

    Hashing makes one extra full pass over the CSV only when requested. The
    caller can pass the result to verify_input_unchanged after reading data.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"CSV file not found: {source}")
    stat = source.stat()
    result: dict[str, Any] = {
        "path": str(source.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
        "device": stat.st_dev,
        "inode": stat.st_ino,
        "sha256": None,
    }
    if hash_input:
        digest = hashlib.sha256()
        with source.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        result["sha256"] = digest.hexdigest()
        verify_input_unchanged(source, result)
    return result


def verify_input_unchanged(path: Path, recorded: dict[str, Any]) -> None:
    """Detect ordinary edits/replacements during hashing or data loading."""
    current = input_metadata(path, hash_input=False)
    keys = ("path", "size_bytes", "mtime_ns", "ctime_ns", "device", "inode")
    if any(current[key] != recorded[key] for key in keys):
        raise ValueError(f"Input CSV changed during this run; retry with stable input files: {path}")


def _commit_file(temporary: Path, target: Path, overwrite: bool) -> None:
    """Atomically replace, or create without clobbering a racing new file."""
    if overwrite:
        os.replace(temporary, target)
    else:
        # Both paths share a directory/filesystem. A hard link is an atomic
        # no-replace create: if target appeared meanwhile, FileExistsError wins.
        os.link(temporary, target)


def write_outputs(
    total: pd.DataFrame,
    report: dict[str, Any],
    parquet_path: Path,
    report_path: Path,
    *,
    input_paths: list[Path] | None = None,
    overwrite: bool = False,
) -> None:
    """Stage both results completely, then commit each individual file.

    Parquet preserves the notebook's index policy, including duplicate indices.
    Serialization errors leave previous result files untouched. Per-file
    commits are atomic; the pair is not a transaction. A second-commit failure
    raises OutputCommitError naming the result already saved. Temporary files
    are removed on both success and failure; created directories may remain.

    Args:
        total: Prepared concatenated data.
        report: Strictly JSON-compatible report.
        parquet_path: Parquet destination.
        report_path: JSON destination.
        input_paths: Input CSVs protected from output-path aliasing.
        overwrite: Permit replacement of existing regular destination files.
    """
    if importlib.util.find_spec("pyarrow") is None:
        raise ImportError("Parquet output requires pyarrow. Install this folder's requirements.txt first.")
    targets = [Path(parquet_path).expanduser(), Path(report_path).expanduser()]
    sources = input_paths or []
    check_output_paths(sources, targets, overwrite)
    report_text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary_paths: list[Path] = []
    committed: list[Path] = []
    try:
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            handle, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
            os.close(handle)
            temporary_paths.append(Path(name))
        try:
            total.to_parquet(temporary_paths[0], engine="pyarrow", index=None)
        except (ValueError, TypeError, NotImplementedError) as error:
            raise ValueError(
                "Cannot serialize the merged table to Parquet without changing its values/types. "
                "If train/test ID types differ, use --id-dtype string; otherwise review the input schema. "
                f"Original error: {error}"
            ) from error
        temporary_paths[1].write_text(report_text, encoding="utf-8")
        check_output_paths(sources, targets, overwrite)
        for temporary, target in zip(temporary_paths, targets):
            try:
                _commit_file(temporary, target, overwrite)
            except OSError as error:
                if committed:
                    raise OutputCommitError(
                        f"Partial output commit: saved {committed[0]}, but could not save {target}. "
                        f"The report may be absent or from an earlier run. Cause: {error}"
                    ) from error
                raise
            committed.append(target)
    finally:
        pending_error = sys.exc_info()[0] is not None
        cleanup_errors: list[str] = []
        for path in temporary_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError as error:
                cleanup_errors.append(f"{path}: {error}")
        if cleanup_errors:
            detail = "Could not clean temporary output files: " + "; ".join(cleanup_errors)
            if pending_error:
                warnings.warn(detail, RuntimeWarning)
            else:
                raise OSError(f"Outputs were saved, but {detail}")
