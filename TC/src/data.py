"""CSV input validation and identifier-safe submission construction."""

from __future__ import annotations

import csv
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_complex_dtype, is_numeric_dtype


def read_csv(
    path: str | Path,
    *,
    id_column: str = "ID",
    group_column: str | None = None,
    require_group: bool = True,
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """Read a comma-separated dataset without losing leading zeros in IDs.

    Args:
        path: Training, test, or submission-template CSV.
        id_column: Identifier column to retain as text.
        group_column: Optional group identifier to retain as text.
        require_group: Require a configured group column during training;
            False permits its absence at inference but validates it if present.
        encoding: CSV text encoding.

    Returns:
        A nonempty dataframe with unambiguous column names.

    Raises:
        ValueError: The header is missing, duplicated, or contains blank names.
        FileNotFoundError: The requested input does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {path}")
    _validate_column_names(id_column=id_column, group_column=group_column)
    if not isinstance(require_group, bool):
        raise ValueError("require_group must be a bool.")
    try:
        with path.open("r", encoding=encoding, newline="") as stream:
            reader = csv.reader(stream, strict=True)
            try:
                header = next(reader, None)
                if not header:
                    raise ValueError(f"CSV has no header: {path}")
                header[0] = header[0].lstrip("\ufeff")
                if any(not column.strip() for column in header):
                    raise ValueError(f"CSV has an empty column name: {path}")
                if len(header) != len(set(header)):
                    raise ValueError(f"CSV contains duplicate column names: {path}")
                # pandas may infer an index and shift fields on a wide row.
                # Check record widths before parsing to prevent that conversion.
                for row in reader:
                    if not row:
                        continue
                    if len(row) != len(header):
                        raise ValueError(
                            f"CSV field count mismatch at line {reader.line_num}: "
                            f"expected {len(header)}, received {len(row)} ({path})."
                        )
            except csv.Error as exc:
                raise ValueError(
                    f"Malformed CSV quoting near line {reader.line_num} ({path}): {exc}"
                ) from exc
        required_columns = [id_column] + ([] if group_column is None or not require_group else [group_column])
        missing = [name for name in required_columns if name not in header]
        if missing:
            raise ValueError(f"Missing identifier columns: {missing}")
        text_columns = [id_column] + ([] if group_column is None or group_column not in header else [group_column])
        # A string dtype alone still applies pandas' NA token recognition.
        # Converters preserve literal IDs such as NA, NULL, nan and 0001;
        # ordinary numerical columns retain pandas' normal missing-value parse.
        frame = pd.read_csv(
            path, encoding=encoding, converters={name: _literal_identifier for name in text_columns}
        )
    except UnicodeError as exc:
        raise ValueError(f"Could not decode CSV using encoding={encoding!r}: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Malformed CSV ({path}): {exc}") from exc
    for name in text_columns:
        frame[name] = frame[name].astype("string")
    validate_ids(frame, id_column=id_column)
    if group_column is not None and group_column in frame:
        validate_groups(frame, group_column=group_column)
    return frame


def _literal_identifier(value: str) -> str:
    """Preserve a parsed CSV identifier without applying NA token coercion."""
    return value


def _validate_column_names(
    *, id_column: str, target_column: str | None = None, group_column: str | None = None
) -> None:
    """Reject missing or overlapping column roles before data conversion."""
    names = [id_column] + [name for name in (target_column, group_column) if name is not None]
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("ID, target, and group column names must be nonempty strings.")
    if len(set(names)) != len(names):
        raise ValueError("ID, target, and group columns must be distinct.")


def _identifier_kind(identifiers: pd.Series, *, column: str) -> str:
    """Validate homogeneous string or integer keys without lossy coercion."""
    if identifiers.isna().any():
        raise ValueError(f"{column} contains a missing or blank identifier.")
    values = identifiers.tolist()
    if all(isinstance(value, str) for value in values):
        if any(not value.strip() for value in values):
            raise ValueError(f"{column} contains a missing or blank identifier.")
        return "string"
    if all(isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)) for value in values):
        return "integer"
    raise ValueError(
        f"{column} identifiers must be uniformly strings or uniformly integers. "
        "Mixed types, floating-point values, booleans, and complex values are ambiguous; "
        "normalize identifiers explicitly before calling the DataFrame API."
    )


def _validate_identifier_frame(frame: pd.DataFrame) -> None:
    """Check the frame structure shared by row and group identifiers."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("The input dataframe must contain at least one row.")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate dataframe column names are not supported.")
    if any(not isinstance(name, str) or not name.strip() for name in frame.columns):
        raise ValueError("Dataframe column names must be nonempty strings.")


def validate_ids(frame: pd.DataFrame, *, id_column: str) -> None:
    """Reject missing or repeated row identifiers without dropping rows."""
    _validate_column_names(id_column=id_column)
    _validate_identifier_frame(frame)
    if id_column not in frame:
        raise ValueError(f"Missing ID column: {id_column}")
    identifiers = frame[id_column]
    _identifier_kind(identifiers, column=id_column)
    if identifiers.duplicated().any():
        raise ValueError(f"{id_column} must be unique; duplicate IDs were found.")


def validate_groups(frame: pd.DataFrame, *, group_column: str) -> np.ndarray:
    """Return validated group IDs; unlike row IDs, groups may repeat.

    Args:
        frame: Nonempty dataframe containing the group column.
        group_column: Column whose values identify indivisible CV groups.

    Returns:
        A copied one-dimensional array in the dataframe's row order.
    """
    _validate_column_names(id_column=group_column)
    _validate_identifier_frame(frame)
    if group_column not in frame:
        raise ValueError(f"Missing group column: {group_column}")
    _identifier_kind(frame[group_column], column=group_column)
    return frame[group_column].to_numpy(copy=True)


def split_training_frame(
    frame: pd.DataFrame,
    *,
    id_column: str,
    target_column: str,
    group_column: str | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Separate a numeric target and features, excluding row/group identifiers."""
    _validate_column_names(id_column=id_column, target_column=target_column, group_column=group_column)
    validate_ids(frame, id_column=id_column)
    if target_column not in frame:
        raise ValueError(f"Missing target column: {target_column}")
    target = frame[target_column]
    if not is_numeric_dtype(target.dtype) or is_complex_dtype(target.dtype):
        raise ValueError(f"{target_column} must contain real numeric values.")
    try:
        with np.errstate(over="raise", invalid="raise"):
            values = target.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError, OverflowError, FloatingPointError) as exc:
        raise ValueError(f"{target_column} cannot be represented as finite float64 values.") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{target_column} contains NaN or infinite values.")
    excluded = [id_column, target_column]
    if group_column is not None:
        validate_groups(frame, group_column=group_column)
        excluded.append(group_column)
    features = frame.drop(columns=excluded)
    if features.shape[1] == 0:
        raise ValueError("Training data must contain at least one numerical feature.")
    return features, values


def make_submission(
    test: pd.DataFrame,
    predictions: np.ndarray,
    *,
    id_column: str,
    target_column: str,
    template: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Fill a template by matching IDs, or construct a two-column submission.

    Args:
        test: Input rows in prediction order.
        predictions: One finite prediction per test row.
        id_column: Identifier column present in test and template.
        target_column: Submission target column.
        template: Optional sample submission; its row/column order is retained.

    Returns:
        A new submission dataframe, aligned to template IDs when supplied.

    Raises:
        ValueError: IDs, lengths, target names, or predictions are inconsistent.
    """
    _validate_column_names(id_column=id_column, target_column=target_column)
    validate_ids(test, id_column=id_column)
    raw_predictions = np.asarray(predictions)
    if raw_predictions.dtype.kind not in "iuf":
        raise ValueError("Predictions must contain real numeric values, not strings or complex values.")
    try:
        with np.errstate(over="raise", invalid="raise"):
            predictions = raw_predictions.astype(np.float64)
    except (ValueError, TypeError, OverflowError, FloatingPointError) as exc:
        raise ValueError("Predictions cannot be represented as finite float64 values.") from exc
    if predictions.shape != (len(test),) or not np.isfinite(predictions).all():
        raise ValueError("Predictions must contain one finite value per test row.")
    if template is None:
        result = test.loc[:, [id_column]].copy()
        result[target_column] = predictions
        return result
    validate_ids(template, id_column=id_column)
    if target_column not in template:
        raise ValueError(f"Submission template is missing target column: {target_column}")
    if _identifier_kind(test[id_column], column=id_column) != _identifier_kind(template[id_column], column=id_column):
        raise ValueError("Submission template ID types must match test ID types; no implicit coercion is performed.")
    test_ids = pd.Index(test[id_column])
    template_ids = pd.Index(template[id_column])
    if len(test_ids) != len(template_ids) or set(test_ids) != set(template_ids):
        raise ValueError("Submission template IDs must match test IDs exactly.")
    prediction_by_id = pd.Series(predictions, index=test_ids)
    result = template.copy()
    result[target_column] = prediction_by_id.reindex(template_ids).to_numpy()
    return result
