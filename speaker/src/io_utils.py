"""Validated CSV/JSON, guarded output paths and atomic artifact writes."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator

if TYPE_CHECKING:
    import pandas as pd


@contextmanager
def _wide_csv_fields() -> Iterator[None]:
    """Avoid csv.reader's implicit 128 KiB limit, restoring its process setting."""
    previous = csv.field_size_limit()
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:  # C long width can differ across Python platforms.
            limit //= 10
    try:
        yield
    finally:
        csv.field_size_limit(previous)


def _scan_csv(path: str | Path, encoding: str) -> tuple[list[str], int, list[str] | None]:
    """Validate original headers/record widths before pandas can alter them."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise ValueError(f"Input CSV does not exist or is not a file: {source}")
    try:
        with _wide_csv_fields(), source.open("r", encoding=encoding, newline="") as handle:
            reader = csv.reader(handle, strict=True)
            header = next((row for row in reader if row), None)
            if not header or any(not name.strip() for name in header):
                raise ValueError("CSV header is empty or contains a blank column name.")
            if len(set(header)) != len(header):
                raise ValueError("Duplicate CSV headers are not supported.")
            id_position = header.index("ID") if "ID" in header else None
            ids: list[str] | None = [] if id_position is not None else None
            count = 0
            for row in reader:
                if not row:
                    continue  # pandas' default skip_blank_lines=True
                if len(row) != len(header):
                    raise ValueError(
                        f"CSV record ending at physical line {reader.line_num} has "
                        f"{len(row)} fields; expected {len(header)}."
                    )
                count += 1
                if ids is not None:
                    ids.append(row[id_position])
            return header, count, ids
    except (UnicodeError, csv.Error, LookupError) as exc:
        raise ValueError(f"Cannot parse CSV {source}: {exc}") from exc


def read_input_csv(
    path: str | Path, encoding: str = "utf-8-sig", *, preserve_strings: bool = False,
) -> pd.DataFrame:
    """Read a structurally valid CSV using original pandas inference by default.

    Args:
        path: Existing CSV file.
        encoding: Text encoding, UTF-8 with optional BOM by default.
        preserve_strings: Keep cells as literal strings, used for submissions.

    Returns:
        Data in source order. Raw model inputs retain pandas' normal NA handling.

    Raises:
        ValueError: Headers, record widths, encoding or parsing are invalid.
    """
    import pandas as pd

    header, count, _ = _scan_csv(path, encoding)
    options: dict[str, Any] = {"encoding": encoding}
    if preserve_strings:
        options.update(dtype=str, keep_default_na=False)
    try:
        frame = pd.read_csv(Path(path).expanduser(), **options)
    except (UnicodeError, LookupError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Cannot read CSV {path}: {exc}") from exc
    if list(frame.columns) != header or len(frame) != count:
        raise ValueError(f"CSV parser interpretations disagree for {path}; check blank/malformed records.")
    return frame


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant is not allowed: {value}")


def read_json(path: str | Path) -> Any:
    """Read strict UTF-8 JSON; reject duplicate keys and NaN/Infinity."""
    source = Path(path).expanduser()
    try:
        with source.open("r", encoding="utf-8") as handle:
            return json.load(handle, object_pairs_hook=_unique_json_pairs, parse_constant=_reject_json_constant)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"Cannot read JSON {source}: {exc}") from exc


def write_json(path: str | Path, value: Any) -> None:
    """Atomically replace one JSON file after serialization and fsync succeed."""
    destination = Path(path)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None and Path(temporary).exists():
            Path(temporary).unlink()


def _check_output_path(path: str | Path, input_paths: Iterable[str | Path]) -> Path:
    raw = Path(path).expanduser()
    if raw.is_symlink():
        raise ValueError(f"Output must not be a symbolic link: {raw}")
    destination = raw.resolve()
    for value in input_paths:
        source = Path(value).expanduser().resolve()
        if destination == source or destination in source.parents:
            raise ValueError("Output must not overwrite or contain an input path.")
        if source.is_dir() and source in destination.parents:
            raise ValueError("Output must not be inside an input artifact directory.")
    return destination


def check_new_output_dir(path: str | Path, input_paths: Iterable[str | Path] = ()) -> Path:
    """Validate a new/empty output directory without creating it."""
    destination = _check_output_path(path, input_paths)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"Output directory must be new or empty: {destination}")
    return destination


def ensure_new_output_dir(path: str | Path, input_paths: Iterable[str | Path] = ()) -> Path:
    """Create a validated output directory; existing nonempty work is rejected."""
    destination = check_new_output_dir(path, input_paths)
    destination.mkdir(parents=True, exist_ok=True)
    return destination


@contextmanager
def staged_output_dir(path: str | Path, input_paths: Iterable[str | Path] = ()) -> Iterator[Path]:
    """Publish preprocessing files together only after all writes succeed.

    A failed run deletes its temporary directory; it never leaves a partial
    processed dataset at the final path. Inputs are never removed.
    """
    inputs = tuple(input_paths)
    destination = check_new_output_dir(path, inputs)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.building-", dir=destination.parent))
    try:
        yield staging
        check_new_output_dir(destination, inputs)
        if destination.exists():
            destination.rmdir()  # only an empty destination is ever removed
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def ensure_output_file(path: str | Path, input_paths: Iterable[str | Path] = ()) -> Path:
    """Validate a new filename, rejecting input paths and artifact directories."""
    destination = _check_output_path(path, input_paths)
    if destination.exists():
        raise ValueError(f"Output already exists; choose a new filename: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def write_csv_exclusive(frame: pd.DataFrame, path: str | Path, encoding: str = "utf-8-sig") -> None:
    """Publish a fully written CSV without overwriting an existing filename."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding=encoding, newline="", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = handle.name
            frame.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        # Same-directory hard link publishes complete bytes and fails if the
        # destination was created concurrently. No silent overwrite fallback.
        os.link(temporary, destination)
    finally:
        if temporary is not None and Path(temporary).exists():
            Path(temporary).unlink()


def sha256_file(path: str | Path) -> str:
    """Hash bytes in bounded-size blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_row_identity(document: Any) -> dict[str, Any]:
    """Validate optional unique ID strings without normalizing their contents."""
    if not isinstance(document, dict):
        raise ValueError("Row identity must be a JSON object.")
    count = document.get("count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("Row identity count must be a positive integer.")
    column, ids = document.get("id_column"), document.get("ids")
    if column is None and ids is None:
        return document
    if column != "ID" or not isinstance(ids, list) or len(ids) != count:
        raise ValueError("Row identity must contain one ID string per input row.")
    if any(not isinstance(value, str) or not value.strip() for value in ids):
        raise ValueError("ID values must be nonempty strings.")
    if len(set(ids)) != len(ids):
        raise ValueError("ID values must be unique; duplicates cannot identify individual rows.")
    return document


def read_row_identity(path: str | Path, encoding: str = "utf-8-sig") -> dict[str, Any]:
    """Read optional IDs, preserving leading zeros and literal 'NA' as strings."""
    _, count, ids = _scan_csv(path, encoding)
    return validate_row_identity({"count": count, "id_column": "ID" if ids is not None else None, "ids": ids})
