"""Explicit-path input readers and shared dataframe validation."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .artifacts import EmbeddingTable, load_embeddings
from .utils import normalize_ids


def require_columns(frame: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    """Validate a table schema, including ambiguous duplicate headers."""
    if not isinstance(frame, pd.DataFrame) or frame.columns.duplicated().any():
        raise ValueError(f"{name} must be a DataFrame with unique column names.")
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _read_table(path: Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Input table does not exist: {path}")
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle), [])
        if not header or len(set(header)) != len(header):
            raise ValueError("CSV header is empty or has duplicate column names.")
        if columns is not None and set(columns) - set(header):
            raise ValueError(f"CSV is missing required columns: {sorted(set(columns) - set(header))}")
        # Converters preserve literal 'NA'/'NULL' IDs and leading zeroes while
        # ordinary text fields retain pandas' original missing-value behavior.
        converters = {name: str for name in ["userID", "articleID"] if name in header}
        frame = pd.read_csv(path, converters=converters, usecols=columns)
    elif path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(path, columns=None if columns is None else list(columns))
    else:
        raise ValueError(f"Expected a CSV or Parquet table: {path}")
    require_columns(frame, columns or [], path.name)
    return frame


def validate_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate IDs for CLI and direct callers; retain order and repeated views."""
    require_columns(frame, ["userID", "articleID"], "view log")
    if frame.empty:
        raise ValueError("The view log is empty.")
    result = frame.copy()
    for column in ["userID", "articleID"]:
        result[column] = normalize_ids(result[column], column)
    return result


def validate_articles(frame: pd.DataFrame) -> pd.DataFrame:
    """Require a nonempty catalog with one row per canonical article ID."""
    require_columns(frame, ["articleID"], "article catalog")
    if frame.empty:
        raise ValueError("The article catalog is empty.")
    result = frame.copy()
    result["articleID"] = normalize_ids(result["articleID"], "articleID", unique=True)
    return result.reset_index(drop=True)


def read_history(path: Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Read history; optional column projection avoids unused large columns."""
    return validate_history(_read_table(path, columns))


def read_articles(path: Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Read and validate an article catalog."""
    return validate_articles(_read_table(path, columns))


def read_features(path: Path) -> EmbeddingTable:
    """Read saved embeddings or original articleID/textEmbedding Parquet."""
    path = Path(path).expanduser().resolve()
    if path.is_dir() or path.suffix.lower() == ".npz":
        return load_embeddings(path)
    if path.suffix.lower() not in {".parquet", ".pq"}:
        raise ValueError("Features must be a run directory, NPZ artifact or Parquet table.")
    frame = read_articles(path, ["articleID", "textEmbedding"])
    try:
        arrays = [np.asarray(value) for value in frame["textEmbedding"]]
        if any(array.ndim != 1 or array.size == 0 or array.dtype.kind not in "iuf" for array in arrays):
            raise ValueError("Each embedding must be a nonempty numeric vector.")
        vectors = np.stack(arrays)
    except (ValueError, TypeError) as error:
        raise ValueError("textEmbedding must contain equal-length numeric vectors.") from error
    return EmbeddingTable(frame["articleID"].tolist(), vectors, "text-features",
                          {"source_file": path.name, "source_column": "textEmbedding"})


def read_target_users(path: Path) -> list[str]:
    """Read unique target users in first-occurrence order."""
    frame = _read_table(path, ["userID"])
    users = normalize_ids(frame["userID"], "userID")
    if not users:
        raise ValueError("The target-user table is empty.")
    return list(dict.fromkeys(users))
