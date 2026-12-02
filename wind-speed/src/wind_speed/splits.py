"""Auditable random or grouped forward temporal split plans."""

from dataclasses import dataclass
from datetime import datetime
import math
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from .config import TrainConfig
from .preprocessing import require_columns


@dataclass
class SplitPlan:
    """Positional fold indices, valid OOF coverage, and JSON audit records."""

    folds: list[tuple[np.ndarray, np.ndarray]]
    oof_mask: np.ndarray
    audit: list[dict[str, object]]


def parse_timestamps(frame: pd.DataFrame, column: str) -> pd.Series:
    """Require full ISO dates/datetimes; normalize offsets and naive dates to UTC.

    Numeric epochs, month/day-only strings, missing values, and invalid calendar
    dates are rejected. Naive input has the explicit UTC interpretation.
    """
    require_columns(frame, [column])
    values = frame[column]
    if values.isna().any():
        raise ValueError(f"Timestamp column {column!r} contains missing values.")
    if pd.api.types.is_numeric_dtype(values.dtype):
        raise ValueError("Numeric timestamps are ambiguous; provide full ISO date/time values.")
    if not pd.api.types.is_datetime64_any_dtype(values.dtype):
        pattern = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ].*)?$")
        if not values.map(lambda value: isinstance(value, str) and bool(pattern.fullmatch(value))).all():
            raise ValueError("Timestamps must be full ISO YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS values.")
        try:
            awareness = values.map(lambda value: datetime.fromisoformat(value.replace("Z", "+00:00")).utcoffset() is not None)
        except ValueError as exc:
            raise ValueError("Invalid ISO date/time value.") from exc
        if awareness.any() and not awareness.all():
            raise ValueError("Do not mix timezone-naive and timezone-aware timestamps in one input file.")
    try:
        parsed = pd.to_datetime(values, format="ISO8601", errors="raise", utc=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid full timestamps in {column!r}: {exc}") from exc
    if parsed.isna().any():
        raise ValueError("Timestamp parsing produced missing dates.")
    return pd.Series(parsed, index=frame.index)


def prepare_training_order(frame: pd.DataFrame, config: TrainConfig) -> tuple[pd.DataFrame, dict[str, object]]:
    """Stable-sort temporal training only; never infer dates from features or IDs."""
    if config.split == "random":
        return frame.reset_index(drop=True).copy(), {"strategy": "random", "chronology_claim": False}
    timestamps = parse_timestamps(frame, config.time_column)
    order = np.argsort(timestamps.to_numpy(), kind="stable")
    ordered = frame.iloc[order].reset_index(drop=True).copy()
    ordered_timestamps = timestamps.iloc[order]
    return ordered, {
        "strategy": "time",
        "time_column": config.time_column,
        "timezone_policy": "UTC; naive ISO dates/datetimes interpreted as UTC",
        "sort": "stable ascending timestamp; whole timestamp groups",
        "unique_timestamp_groups": int(timestamps.nunique()),
        "training_start": ordered_timestamps.iloc[0].isoformat(),
        "training_cutoff": ordered_timestamps.iloc[-1].isoformat(),
        "gap_groups": config.gap_groups,
        "gap_unit": "distinct timestamp groups, not rows or elapsed hours",
    }


def _groups(frame: pd.DataFrame, column: str) -> tuple[np.ndarray, pd.DatetimeIndex]:
    timestamps = parse_timestamps(frame, column)
    if not timestamps.is_monotonic_increasing:
        raise ValueError("Temporal split input must be sorted by full timestamp.")
    unique = pd.DatetimeIndex(timestamps.drop_duplicates())
    group_ids = pd.Categorical(timestamps, categories=unique, ordered=True).codes
    return group_ids, unique


def _audit(frame, train_index, validation_index, column, gap_groups):
    result = {"train_rows": len(train_index), "validation_rows": len(validation_index)}
    if column is not None:
        train_time = parse_timestamps(frame.iloc[train_index], column)
        valid_time = parse_timestamps(frame.iloc[validation_index], column)
        result.update({
            "train_start": train_time.min().isoformat(),
            "train_end": train_time.max().isoformat(),
            "validation_start": valid_time.min().isoformat(),
            "validation_end": valid_time.max().isoformat(),
            "train_groups": int(train_time.nunique()),
            "validation_groups": int(valid_time.nunique()),
            "gap_groups": gap_groups,
        })
    return result


def outer_split(frame: pd.DataFrame, config: TrainConfig) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Make a development/holdout partition with an optional temporal group gap."""
    if config.split == "random":
        train_index, validation_index = train_test_split(
            np.arange(len(frame)), test_size=config.holdout_fraction, random_state=config.seed
        )
    else:
        group_ids, unique = _groups(frame, config.time_column)
        valid_groups = max(1, math.ceil(len(unique) * config.holdout_fraction))
        validation_start = len(unique) - valid_groups
        training_end = validation_start - config.gap_groups
        if training_end < 1:
            raise ValueError("Insufficient timestamp groups for holdout_fraction and gap_groups.")
        train_index = np.flatnonzero(group_ids < training_end)
        validation_index = np.flatnonzero(group_ids >= validation_start)
    audit = _audit(frame, train_index, validation_index, config.time_column, config.gap_groups)
    audit["excluded_gap_rows"] = len(frame) - len(train_index) - len(validation_index)
    return train_index, validation_index, audit


def inner_splits(frame: pd.DataFrame, config: TrainConfig) -> SplitPlan:
    """Use shuffled KFold or expanding training windows over whole time groups."""
    if config.split == "random":
        if len(frame) < config.cv:
            raise ValueError(f"cv={config.cv} exceeds {len(frame)} development/training rows after holdout split.")
        folds = list(KFold(n_splits=config.cv, shuffle=True, random_state=config.seed).split(frame))
    else:
        group_ids, unique = _groups(frame, config.time_column)
        block_size = len(unique) // (config.cv + 1)
        first_validation = len(unique) - config.cv * block_size
        if block_size < 1 or first_validation <= config.gap_groups:
            raise ValueError(
                f"Insufficient timestamp groups ({len(unique)}) for cv={config.cv} "
                f"and gap_groups={config.gap_groups}; reduce cv/gap or provide more history."
            )
        folds = []
        for fold in range(config.cv):
            start = first_validation + fold * block_size
            train_index = np.flatnonzero(group_ids < start - config.gap_groups)
            validation_index = np.flatnonzero((group_ids >= start) & (group_ids < start + block_size))
            folds.append((train_index, validation_index))
    mask = np.zeros(len(frame), dtype=bool)
    audit = []
    for number, (train_index, validation_index) in enumerate(folds):
        if len(train_index) == 0 or len(validation_index) == 0 or np.any(mask[validation_index]):
            raise ValueError("Invalid fold plan: empty training/validation or repeated OOF rows.")
        mask[validation_index] = True
        record = _audit(frame, train_index, validation_index, config.time_column, config.gap_groups)
        record["fold"] = number + 1
        audit.append(record)
    return SplitPlan(folds, mask, audit)


def validate_future_input(frame: pd.DataFrame, metadata: dict[str, object]) -> None:
    """Require time-mode prediction rows strictly after the complete training cutoff."""
    split_audit = metadata.get("split_audit", {})
    if split_audit.get("strategy") != "time":
        return
    timestamps = parse_timestamps(frame, split_audit["time_column"])
    cutoff = pd.Timestamp(split_audit["training_cutoff"])
    if (timestamps <= cutoff).any():
        raise ValueError(
            "Temporal inference requires every timestamp to be strictly after the full training "
            f"cutoff {cutoff.isoformat()}; retrospective prediction would reuse future information."
        )
