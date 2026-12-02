"""Strict prediction decoding and sample-submission row alignment."""

from __future__ import annotations

from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from .artifacts import validate_classes
from .io_utils import read_input_csv, read_row_identity, validate_row_identity

if TYPE_CHECKING:
    import pandas as pd


def validate_submission_input(
    sample_path: str | Path,
    test_identity: dict[str, Any],
    encoding: str = "utf-8-sig",
    allow_positional: bool = False,
) -> pd.DataFrame:
    """Validate sample columns and identities before loading the ML model."""
    if not isinstance(allow_positional, bool):
        raise ValueError("allow_positional must be boolean.")
    identity = validate_row_identity(test_identity)
    sample = read_input_csv(sample_path, encoding, preserve_strings=True)
    sample_identity = read_row_identity(sample_path, encoding)
    if "Target" not in sample.columns:
        raise ValueError("sample_submission.csv must contain a Target column.")
    if len(sample) != identity["count"]:
        raise ValueError("Sample submission and test data row counts differ.")
    if identity["id_column"] == "ID" and sample_identity["id_column"] == "ID":
        if identity["ids"] != sample_identity["ids"]:
            raise ValueError("Ordered ID values differ between sample submission and test data.")
    elif not allow_positional:
        raise ValueError(
            "Both test and sample submission need ID for verified alignment. "
            "If you know their row order matches, use --allow-positional-submission explicitly."
        )
    return sample


def build_submission(
    sample_path: str | Path,
    predictions: Sequence[int],
    classes: list[Any],
    test_identity: dict[str, Any],
    encoding: str = "utf-8-sig",
    allow_positional: bool = False,
) -> pd.DataFrame:
    """Decode strict class IDs and replace only Target after alignment checks.

    Args:
        sample_path: Template containing Target and preferably unique ID values.
        predictions: Integer argmax outputs in test row order, not probabilities.
        classes: Ordered LabelEncoder classes.
        test_identity: Ordered IDs and row count from the actual test input.
        encoding: Template text encoding.
        allow_positional: Explicit fallback only when an ID column is absent.

    Returns:
        Template with Target replaced and all other cell strings unchanged.
    """
    labels = validate_classes(classes)
    sample = validate_submission_input(sample_path, test_identity, encoding, allow_positional)
    try:
        predicted = list(predictions)
    except TypeError as exc:
        raise ValueError("Predictions must be a sequence of class IDs.") from exc
    if len(predicted) != len(sample):
        raise ValueError("Prediction and submission row counts differ.")
    for value in predicted:
        if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= int(value) < len(labels):
            raise ValueError("Each prediction must be an integer within the saved label range.")
    sample["Target"] = [labels[int(value)] for value in predicted]
    return sample
