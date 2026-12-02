"""Validate inputs and reproduce the notebook's feature transformations."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OrdinalEncoder, RobustScaler, StandardScaler

from .config import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN, TIME_COLUMN

Scaler = StandardScaler | MinMaxScaler | RobustScaler


def require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    """Require a nonempty frame, unambiguous headers, and named columns."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("Input data has no rows.")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate column names are not supported.")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def validate_ids(frame: pd.DataFrame) -> None:
    """Reject missing or duplicate row identifiers."""
    require_columns(frame, [ID_COLUMN])
    if frame[ID_COLUMN].isna().any():
        raise ValueError("ID values must not be missing.")
    if frame[ID_COLUMN].duplicated().any():
        raise ValueError("ID values must be unique within each input file.")


def log_target(frame: pd.DataFrame) -> np.ndarray:
    """Compute np.log of strictly positive, finite numeric wind speeds.

    Args:
        frame: Training data containing the original wind-speed target.

    Returns:
        One-dimensional array of log-transformed target values.

    Raises:
        ValueError: Values are missing, nonnumeric, infinite, zero, or negative.
    """
    require_columns(frame, [TARGET_COLUMN])
    try:
        values = pd.to_numeric(frame[TARGET_COLUMN], errors="raise").to_numpy(
            dtype=np.float64
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{TARGET_COLUMN!r} must be numeric.") from exc
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError(
            "Wind speeds must be finite and strictly positive for np.log; "
            "the original notebook has no imputation, clipping, or log1p step."
        )
    return np.log(values)


def fit_time_encoder(frame: pd.DataFrame) -> LabelEncoder:
    """Fit the time LabelEncoder on the complete training frame, as supplied."""
    require_columns(frame, FEATURE_COLUMNS)
    if frame[TIME_COLUMN].isna().any():
        raise ValueError(f"{TIME_COLUMN!r} contains missing values.")
    try:
        return LabelEncoder().fit(frame[TIME_COLUMN])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{TIME_COLUMN!r} has incompatible category types.") from exc


def encode_features(frame: pd.DataFrame, encoder: LabelEncoder) -> np.ndarray:
    """Select the eight original features and encode the measurement time.

    The fitted label ordering is reused. No category fallback, imputation,
    additional feature, or implicit dropping of rows is introduced.
    """
    require_columns(frame, FEATURE_COLUMNS)
    features = frame.loc[:, list(FEATURE_COLUMNS)].copy()
    if features.isna().any().any():
        columns = features.columns[features.isna().any()].tolist()
        raise ValueError(f"Feature values must not be missing: {columns}")
    try:
        features[TIME_COLUMN] = encoder.transform(features[TIME_COLUMN])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{TIME_COLUMN!r} contains unseen or incompatible categories; "
            "reuse the training categories."
        ) from exc
    try:
        numeric = features.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("All selected features except measurement time must be numeric.") from exc
    if not np.isfinite(numeric).all():
        raise ValueError("Selected numeric features contain infinite values.")
    return numeric


def make_scaler(name: str, protocol: str = "safe") -> Scaler:
    """Use the actual requested scaler; preserve the old typo only in notebook mode."""
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    if name == "robust":
        if protocol == "safe":
            return RobustScaler()
        warnings.warn(
            "The notebook's robust option actually constructs MinMaxScaler. "
            "That behavior is preserved; it is not RobustScaler.",
            UserWarning,
            stacklevel=2,
        )
        return MinMaxScaler()
    raise ValueError(f"Unknown scaler: {name!r}")


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Check features without learning any categories or statistics."""
    require_columns(frame, FEATURE_COLUMNS)
    selected = frame.loc[:, list(FEATURE_COLUMNS)].copy()
    if selected.isna().any().any():
        raise ValueError("Selected features contain missing values.")
    numeric_columns = [name for name in FEATURE_COLUMNS if name != TIME_COLUMN]
    try:
        numeric = selected[numeric_columns].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("All selected features except measurement time must be numeric.") from exc
    if not np.isfinite(numeric).all():
        raise ValueError("Selected numeric features contain infinite values.")
    return selected


@dataclass
class FoldPreprocessor:
    """A fitted encoder and scaler owned by one training fold."""

    encoder: OrdinalEncoder | LabelEncoder
    scaler: Scaler
    protocol: str = "safe"
    fit_row_count: int = 0

    @classmethod
    def fit(cls, frame: pd.DataFrame, scaler_name: str) -> "FoldPreprocessor":
        """Learn categories and numeric scaling from this fold's training rows."""
        selected = validate_features(frame)
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float64)
        try:
            encoder.fit(selected[[TIME_COLUMN]])
        except (TypeError, ValueError) as exc:
            raise ValueError("Measurement-time categories have incompatible types.") from exc
        result = cls(encoder=encoder, scaler=make_scaler(scaler_name), fit_row_count=len(frame))
        result.scaler.fit(result.encode(frame))
        return result

    def encode(self, frame: pd.DataFrame) -> np.ndarray:
        """Apply fitted category order; unseen safe-mode categories become -1."""
        if self.protocol == "notebook":
            return encode_features(frame, self.encoder)
        selected = validate_features(frame)
        try:
            selected[TIME_COLUMN] = self.encoder.transform(selected[[TIME_COLUMN]]).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError("Measurement-time categories cannot be encoded.") from exc
        return selected.to_numpy(dtype=np.float64)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Transform with this fold's fitted preprocessing state."""
        transformed = self.scaler.transform(self.encode(frame))
        if not np.isfinite(transformed).all():
            raise ValueError("Preprocessing produced non-finite values.")
        return transformed


def inverse_target(log_values: np.ndarray) -> np.ndarray:
    """Apply the original np.exp(...).round(2), rejecting numerical overflow."""
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.exp(np.asarray(log_values, dtype=np.float64)).round(2)
    if not np.isfinite(values).all():
        raise ValueError("Exponentiating the model predictions produced non-finite values.")
    return values
