"""Shared validation, device selection, and UTF-8 CSV output."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

EMBEDDING_MODEL = "distiluse-base-multilingual-cased-v1"
QUESTION_COLUMNS = ("질문_1", "질문_2")
ANSWER_COLUMNS = tuple(f"답변_{i}" for i in range(1, 6))


class TextEncoder(Protocol):
    """SentenceTransformer-compatible interface for offline injection."""

    def encode(self, sentences: Any, **kwargs: Any) -> np.ndarray:
        """Encode a string or a sequence of strings."""
        ...


def require_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    """Raise ValueError when required input columns are missing."""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def require_text(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    """Validate text without silently filling nulls or converting numbers."""
    columns = tuple(columns)
    require_columns(frame, columns)
    for column in columns:
        if not frame[column].map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"Column {column!r} must contain non-null strings.")


def resolve_device(device: str = "auto") -> str:
    """Resolve auto to CUDA when available, otherwise CPU."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_encoder(
    model_name: str = EMBEDDING_MODEL, device: str = "auto"
) -> TextEncoder:
    """Load the requested sentence encoder only when it is needed."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=resolve_device(device))


def write_csv(frame: pd.DataFrame, path: str | Path) -> None:
    """Write a CSV without an index, creating its parent directory."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False, encoding="utf-8-sig")
