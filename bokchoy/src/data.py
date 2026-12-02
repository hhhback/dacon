"""CSV discovery, case pairing, and validated submission output."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping
import csv
import unicodedata

import numpy as np
import pandas as pd

TIME_COLUMN = "시간"
TARGET_COLUMN = "rate"
RESERVED_SENSOR_COLUMNS = frozenset({
    TARGET_COLUMN, "target", "label", "Case", "case", "case_id", "target_time",
    "source_start", "source_end", "row_index",
})


@dataclass
class RawCase:
    """One sensor file and its training labels or submission template."""

    case_id: str
    frame: pd.DataFrame
    template: pd.DataFrame
    training: bool


@dataclass
class PreparedCase:
    """Aligned daily inputs and output rows for one case."""

    case_id: str
    X: np.ndarray
    y: np.ndarray | None
    template: pd.DataFrame


def validate_case_id(case_id: str) -> str:
    """Validate a portable single filename component without rewriting the ID."""
    invalid = '<>:"/\\|?*'
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if (not isinstance(case_id, str) or not case_id or case_id in {".", ".."}
            or case_id.endswith((" ", ".")) or any(c in invalid or ord(c) < 32 for c in case_id)
            or case_id.split(".", 1)[0].upper() in reserved):
        raise ValueError(f"Case ID must be a portable filename component: {case_id!r}")
    return case_id


def _case_key(case_id: str) -> str:
    return unicodedata.normalize("NFC", case_id).casefold()


def csv_files(directory: str | Path) -> dict[str, Path]:
    """List CSV files in deterministic case-ID order, rejecting empty folders."""
    directory = Path(directory).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f"CSV directory does not exist: {directory}")
    paths = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".csv")
    if not paths:
        raise ValueError(f"No CSV files found in {directory}")
    result: dict[str, Path] = {}
    portable_keys: set[str] = set()
    for path in paths:
        validate_case_id(path.stem)
        key = _case_key(path.stem)
        if key in portable_keys:
            raise ValueError(f"Duplicate case ID {path.stem!r} in {directory}")
        portable_keys.add(key)
        result[path.stem] = path
    return result


def read_csv(path: Path, encoding: str = "utf-8-sig") -> pd.DataFrame:
    """Read a nonempty CSV without silently accepting duplicate column names."""
    with path.open(encoding=encoding, newline="") as stream:
        header = next(csv.reader(stream), [])
    if header:
        header[0] = header[0].removeprefix("\ufeff")
    if (not header or any(not name or name != name.strip() for name in header)
            or len(header) != len(set(header))):
        raise ValueError(f"Empty or duplicated CSV header in {path}")
    frame = pd.read_csv(path, encoding=encoding)
    if frame.empty:
        raise ValueError(f"Empty CSV: {path}")
    return frame


def parse_times(values: pd.Series, context: str) -> pd.Series:
    """Parse timezone-naive local timestamps, never numeric epoch nanoseconds.

    All cases must use the same local time convention. Offset-aware timestamps
    require an explicit conversion by the data owner before this pipeline.
    """
    if not isinstance(values, pd.Series) or values.empty:
        raise ValueError(f"Missing timestamps in {context}")
    if pd.api.types.is_numeric_dtype(values.dtype) or any(
        isinstance(value, (int, float, np.number)) and not pd.isna(value) for value in values
    ):
        raise ValueError(f"Numeric timestamps require an explicit unit conversion in {context}")
    try:
        times = pd.to_datetime(values, errors="raise", format="mixed")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid timestamps in {context}: {exc}") from exc
    if not pd.api.types.is_datetime64_any_dtype(times.dtype) or isinstance(times.dtype, pd.DatetimeTZDtype):
        raise ValueError(f"Use timezone-naive local timestamps consistently in {context}")
    if times.isna().any() or times.duplicated().any():
        raise ValueError(f"Missing or duplicate timestamps in {context}")
    if not times.is_monotonic_increasing:
        raise ValueError(f"Timestamps must be chronological in {context}; sort the source explicitly")
    return times


def iter_cases(
    input_dir: str | Path,
    target_dir: str | Path,
    *,
    training: bool,
    encoding: str = "utf-8-sig",
) -> Iterator[RawCase]:
    """Pair inputs and targets by exact filename stem rather than zip order.

    Args:
        input_dir: Sensor CSV directory.
        target_dir: Label CSV directory or prediction template directory.
        training: Whether numeric rate values are required.
        encoding: CSV character encoding.

    Yields:
        Cases sorted by ID, reading only one input/template pair at a time.
        Inference never reads rate values as model inputs.
    """
    inputs, targets = csv_files(input_dir), csv_files(target_dir)
    if set(inputs) != set(targets):
        raise ValueError(
            f"Case file mismatch: missing targets={sorted(set(inputs)-set(targets))}; "
            f"missing inputs={sorted(set(targets)-set(inputs))}"
        )
    for case_id, path in inputs.items():
        frame, template = read_csv(path, encoding), read_csv(targets[case_id], encoding)
        if TARGET_COLUMN in frame:
            raise ValueError(f"Sensor input {path} contains reserved target column {TARGET_COLUMN!r}")
        if TIME_COLUMN not in template:
            raise ValueError(f"{targets[case_id]} needs column {TIME_COLUMN!r}")
        times = parse_times(template[TIME_COLUMN], str(targets[case_id]))
        if times.dt.normalize().duplicated().any():
            raise ValueError(f"Multiple target rows for one date in {case_id}")
        if training:
            if TARGET_COLUMN not in template:
                raise ValueError(f"{targets[case_id]} needs column {TARGET_COLUMN!r}")
            labels = pd.to_numeric(template[TARGET_COLUMN], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(labels).all():
                raise ValueError(f"Nonfinite training targets in {case_id}")
        yield RawCase(case_id, frame, template, training)


def load_cases(
    input_dir: str | Path,
    target_dir: str | Path,
    *,
    training: bool,
    encoding: str = "utf-8-sig",
) -> list[RawCase]:
    """Materialize :func:`iter_cases` for algorithms requiring all cases."""
    return list(iter_cases(input_dir, target_dir, training=training, encoding=encoding))


def write_submissions(
    cases: list[PreparedCase],
    predictions: Mapping[str, np.ndarray],
    output_dir: str | Path,
    *,
    decimals: int | None = 6,
) -> list[Path]:
    """Validate every case before writing rate values into original templates.

    File lengths, row order, time strings, and extra template columns are kept.
    Output directory must be empty to avoid destroying previous predictions.
    """
    if not cases:
        raise ValueError("At least one prediction case is required")
    for case in cases:
        validate_case_id(case.case_id)
    if len({_case_key(c.case_id) for c in cases}) != len(cases):
        raise ValueError("Duplicate prepared case IDs")
    if decimals is not None and (type(decimals) is not int or not 0 <= decimals <= 15):
        raise ValueError("decimals must be None or an integer from 0 through 15")
    if set(predictions) != {c.case_id for c in cases}:
        raise ValueError("Prediction case IDs do not match the templates")
    outputs: list[tuple[str, pd.DataFrame]] = []
    for case in cases:
        raw = np.asarray(predictions[case.case_id])
        if not (raw.ndim == 1 or (raw.ndim == 2 and raw.shape[1] == 1)) or np.iscomplexobj(raw):
            raise ValueError(f"Prediction for {case.case_id} must have shape (n,) or (n, 1)")
        prediction = raw.astype(np.float64).reshape(-1)
        if not len(case.template) or len(prediction) != len(case.template) or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid prediction count or nonfinite values for {case.case_id}")
        frame = case.template.copy()
        try:
            with np.errstate(over="raise", invalid="raise"):
                rounded = prediction if decimals is None else prediction.round(decimals)
        except FloatingPointError as exc:
            raise ValueError(f"Prediction rounding overflow for {case.case_id}") from exc
        if not np.isfinite(rounded).all():
            raise ValueError(f"Nonfinite rounded predictions for {case.case_id}")
        frame[TARGET_COLUMN] = rounded
        outputs.append((case.case_id, frame))
    destination = Path(output_dir).expanduser()
    from .artifacts import atomic_directory
    with atomic_directory(destination) as stage:
        for case_id, frame in outputs:
            frame.to_csv(stage / f"{case_id}.csv", index=False, encoding="utf-8-sig")
    return [destination / f"{case_id}.csv" for case_id, _ in outputs]
