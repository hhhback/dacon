"""Preserve the train/test concatenation in EDA.ipynb, cell 2."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

RATING_COLUMN = "Book-Rating"
SOURCE_COLUMN = "data_src"
TEST_RATING = -9
EDA_COLUMNS = ("User-ID", "Book-ID", "Location", "Age")


@dataclass(frozen=True)
class PreparedData:
    """Merged data and metadata, without retaining two redundant full frames.

    Attributes:
        total: Concatenation in train-column order, retaining both indices.
        train_shape: Shape after the train source marker is assigned.
        test_shape: Shape after the test rating and source marker are assigned.
        dropped_test_columns: Columns found only in test, excluded from total.
    """

    total: pd.DataFrame
    train_shape: tuple[int, int]
    test_shape: tuple[int, int]
    dropped_test_columns: tuple[str, ...]


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...] | list[str], name: str) -> None:
    """Check column names without coercing or filling any input values."""
    if not frame.columns.is_unique:
        duplicate = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"{name} contains duplicate column names: {duplicate!r}")
    invalid = [column for column in frame.columns if not isinstance(column, str) or not column.strip()]
    if invalid:
        raise ValueError(f"{name} has empty or non-string column names: {invalid!r}")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def prepare_data(train: pd.DataFrame, test: pd.DataFrame) -> PreparedData:
    """Add notebook markers and concatenate test in the train schema.

    The function intentionally keeps the original row indices. Missing values,
    ages, duplicate observations, ID types and existing train ratings are not
    modified. An existing test rating is overwritten with -9, as in the source.

    Args:
        train: Raw training data with a rating and the notebook's EDA columns.
        test: Raw test data with every training feature column.

    Returns:
        Frames with the notebook's exact column-alignment semantics.

    Raises:
        ValueError: A required column is absent or names are duplicated.
    """
    _require_columns(train, [RATING_COLUMN, *EDA_COLUMNS], "train")
    _require_columns(test, [], "test")
    # Assigning whole columns creates new arrays; feature arrays can be shared
    # until concat. Avoid mutating shared arrays through .loc/.iloc here.
    train_marked = train.copy(deep=False)
    test_marked = test.copy(deep=False)
    train_marked[SOURCE_COLUMN] = "train"
    test_marked[RATING_COLUMN] = TEST_RATING
    test_marked[SOURCE_COLUMN] = "test"
    _require_columns(test_marked, list(train_marked.columns), "test")
    dropped = tuple(column for column in test_marked.columns if column not in train_marked.columns)
    total = pd.concat(
        [train_marked, test_marked[train_marked.columns]],
        axis=0,
    )
    return PreparedData(total, train_marked.shape, test_marked.shape, dropped)
