"""Export the notebook's displayed EDA results as a JSON-compatible report."""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from .preprocess import PreparedData, RATING_COLUMN, SOURCE_COLUMN, TEST_RATING


def _json_scalar(value: Any) -> Any:
    """Convert pandas/numpy scalars and missing values into valid JSON values."""
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return value.isoformat()
    return value


def build_report(prepared: PreparedData) -> dict[str, Any]:
    """Compute the same summary statistics shown in notebook cells 3–9.

    Shape statistics refer to the marked train/test frames, just as in the
    notebook. Unique counts use pandas' default ``dropna=True``. The age
    summary retains ``describe().round(2)`` behavior for the inferred dtype.

    Args:
        prepared: Frames produced by :func:`prepare_data`.

    Returns:
        A report ready for strict JSON serialization, with missing stats null.
    """
    total = prepared.total
    age_summary = total["Age"].describe().round(2)
    return {
        "train_shape": list(prepared.train_shape),
        "test_shape": list(prepared.test_shape),
        "total_shape": list(total.shape),
        "columns": list(total.columns),
        "dtypes": {column: str(dtype) for column, dtype in total.dtypes.items()},
        # A temporary boolean column instead of an N x M boolean DataFrame.
        "null_counts": {column: int(total[column].isna().sum()) for column in total.columns},
        "unique_counts": {
            "User-ID": int(total["User-ID"].nunique()),
            "Book-ID": int(total["Book-ID"].nunique()),
            "Location": int(total["Location"].nunique()),
        },
        "age_describe": {str(name): _json_scalar(value) for name, value in age_summary.items()},
        "preparation": {
            "source_column": SOURCE_COLUMN,
            "rating_column": RATING_COLUMN,
            "test_rating_placeholder": TEST_RATING,
            "dropped_test_columns": list(prepared.dropped_test_columns),
            "index_reset": False,
            "missing_values_filled": False,
        },
    }
