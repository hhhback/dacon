"""Strict CSV reads and individually atomic, overwrite-protected outputs."""

import csv
from collections import Counter
from collections.abc import Callable
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import warnings

import numpy as np
import pandas as pd

from .config import ID_COLUMN, TARGET_COLUMN
from .preprocessing import require_columns, validate_ids


def normalized_path(path: str | Path) -> Path:
    """Expand user-home notation and resolve symlink/path aliases."""
    return Path(path).expanduser().resolve()


def read_csv(path: str | Path) -> pd.DataFrame:
    """Reject duplicate raw headers and rows with too many fields."""
    source = normalized_path(path)
    if not source.is_file():
        raise FileNotFoundError(f"CSV file not found: {source}")
    try:
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle), None)
        if not header:
            raise ValueError(f"CSV file has no header: {source}")
        duplicate = [name for name, count in Counter(header).items() if count > 1]
        if duplicate:
            raise ValueError(f"Duplicate CSV column headers: {duplicate}")
        if any(not name.strip() for name in header):
            raise ValueError("CSV column headers must not be empty.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.ParserWarning)
            frame = pd.read_csv(source, encoding="utf-8-sig", dtype={ID_COLUMN: "string"}, index_col=False)
    except (UnicodeError, csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError, pd.errors.ParserWarning) as exc:
        raise ValueError(f"Cannot read CSV {source}: {exc}") from exc
    if frame.empty:
        raise ValueError(f"CSV file contains no rows: {source}")
    return frame


def _same_file(first: Path, second: Path) -> bool:
    if first == second:
        return True
    try:
        return first.exists() and second.exists() and os.path.samefile(first, second)
    except OSError:
        return False


def ensure_distinct_paths(inputs: list[str | Path], outputs: list[str | Path]) -> None:
    """Reject resolved paths, symlinks, and hardlinks that alias inputs/outputs."""
    input_paths = [normalized_path(path) for path in inputs]
    output_paths = [normalized_path(path) for path in outputs]
    for index, output in enumerate(output_paths):
        if any(_same_file(output, other) for other in output_paths[:index]):
            raise ValueError("Output paths must be different files.")
        if any(output in other.parents or other in output.parents for other in output_paths[:index]):
            raise ValueError("Output files cannot be parents/children of one another.")
        if any(_same_file(output, source) for source in input_paths):
            raise ValueError("An output path would overwrite an input file (including aliases/hardlinks).")
        if any(source in output.parents for source in input_paths):
            raise ValueError("An output file cannot be placed inside an input file path.")


def check_outputs(paths: list[str | Path], *, overwrite: bool = False) -> None:
    """Fail early if a destination already exists without explicit overwrite."""
    for path in paths:
        destination = normalized_path(path)
        for parent in destination.parents:
            if parent.exists() and not parent.is_dir():
                raise ValueError(f"An output parent is not a directory: {parent}")
        if destination.exists():
            if not destination.is_file():
                raise ValueError(f"Output destination is not a regular file: {destination}")
            if not overwrite:
                raise FileExistsError(f"Output already exists: {destination}; use --overwrite to replace it.")


def atomic_write(path: str | Path, writer: Callable[[Path], None], *, overwrite: bool = False) -> None:
    """Publish one complete file atomically; multiple outputs are not transactional."""
    destination = normalized_path(path)
    check_outputs([destination], overwrite=overwrite)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        writer(temporary)
        if overwrite:
            os.replace(temporary, destination)
        else:
            # Atomic create-only publication also refuses a file created mid-run.
            os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def make_submission(test: pd.DataFrame, template: pd.DataFrame, predictions: np.ndarray) -> pd.DataFrame:
    """Fill only the target column after validating IDs, order, and values."""
    validate_ids(test)
    validate_ids(template)
    require_columns(template, [TARGET_COLUMN])
    values = np.asarray(predictions)
    if values.ndim != 1 or len(values) != len(test) or len(template) != len(test):
        raise ValueError("Prediction, test, and sample-submission row counts must match.")
    if not np.isfinite(values).all():
        raise ValueError("Submission predictions must be finite.")
    if not test[ID_COLUMN].reset_index(drop=True).equals(template[ID_COLUMN].reset_index(drop=True)):
        raise ValueError("sample_submission ID values/order must exactly match test.csv.")
    submission = template.copy()
    submission[TARGET_COLUMN] = values
    return submission


def write_csv(frame: pd.DataFrame, path: str | Path, *, overwrite: bool = False) -> None:
    """Atomically save a UTF-8 CSV without changing row order."""
    atomic_write(path, lambda temporary: frame.to_csv(temporary, index=False, encoding="utf-8"), overwrite=overwrite)


def write_json(data: dict[str, Any], path: str | Path, *, overwrite: bool = False) -> None:
    """Atomically save readable JSON, rejecting NaN/Infinity serialization."""
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic_write(path, lambda temporary: temporary.write_text(content, encoding="utf-8"), overwrite=overwrite)
