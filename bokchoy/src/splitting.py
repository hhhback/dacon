"""Expanding temporal folds grouped by actual calendar date."""

from __future__ import annotations

from datetime import date, datetime
from numbers import Integral
from typing import Sequence

import numpy as np
import pandas as pd


def _timestamps(values: Sequence[object], name: str) -> pd.DatetimeIndex:
    """Validate timestamps without interpreting integers as nanoseconds."""
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a one-dimensional timestamp sequence")
    try:
        raw = list(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a timestamp sequence") from exc
    if not raw:
        raise ValueError(f"{name} must not be empty")
    allowed = (str, datetime, date, np.datetime64, pd.Timestamp)
    if any(not isinstance(value, allowed) or value is pd.NaT for value in raw):
        raise ValueError(f"{name} contains a missing or non-timestamp value")
    try:
        converted = [pd.Timestamp(value) for value in raw]
        if any(pd.isna(value) for value in converted):
            raise ValueError("NaT")
        zones = {str(value.tzinfo) if value.tzinfo is not None else None for value in converted}
        if len(zones) != 1:
            raise ValueError("Mixed timezones")
        result = pd.DatetimeIndex(converted).as_unit("ns")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} needs valid timestamps in one consistent timezone") from exc
    return result


def expanding_date_splits(
    target_dates: Sequence[object],
    n_splits: int = 3,
    gap_days: int = 0,
    source_start: Sequence[object] | None = None,
    source_end: Sequence[object] | None = None,
    purge_overlapping_features: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create chronological validation blocks after an initial warm-up block.

    All samples on the same local calendar date belong to the same validation
    block even when different cases share that date. Training expands strictly
    into the past; no future rows are used. Indices refer to the original input
    order, so callers do not need to reorder their samples first.

    Args:
        target_dates: Timestamp for each label/prediction opportunity.
        n_splits: Number of validation blocks; at least one.
        gap_days: Nonnegative day gap before the first validation timestamp.
        source_start: Earliest actual observation used by each sample.
        source_end: Latest actual observation used by each sample. Training
            labels must also precede the earliest validation observation end
            (forecast origin), even if feature-overlap purging is disabled.
        purge_overlapping_features: Also exclude training rows whose source
            ends at or after the earliest validation source start, minus gap.
            Effective only when observation intervals are supplied.

    Returns:
        A list of (training_indices, validation_indices) NumPy arrays.

    Raises:
        ValueError: Invalid times, future observations, insufficient unique
            dates, inconsistent intervals, or an empty fold after purging.

    Notes:
        The first of n_splits + 1 date blocks is warm-up only. Reusing old
        observations as validation context can be causal; overlap purging is
        an additional conservative policy, not a substitute for availability
        checks. If intervals are supplied, source_end must precede target time.
    """
    if isinstance(n_splits, bool) or not isinstance(n_splits, Integral) or n_splits < 1:
        raise ValueError("n_splits must be a positive integer")
    if isinstance(gap_days, bool) or not isinstance(gap_days, Integral) or gap_days < 0:
        raise ValueError("gap_days must be a nonnegative integer")
    if not isinstance(purge_overlapping_features, bool):
        raise ValueError("purge_overlapping_features must be a boolean")
    times = _timestamps(target_dates, "target_dates")
    dates = times.normalize()
    unique_dates = dates.unique().sort_values()
    if len(unique_dates) < int(n_splits) + 1:
        raise ValueError(
            f"Need at least {int(n_splits) + 1} unique target dates for "
            f"{n_splits} temporal folds; received {len(unique_dates)}"
        )
    if (source_start is None) != (source_end is None):
        raise ValueError("Supply both source_start and source_end, or neither")
    starts = ends = None
    if source_start is not None and source_end is not None:
        starts = _timestamps(source_start, "source_start")
        ends = _timestamps(source_end, "source_end")
        if len(starts) != len(times) or len(ends) != len(times):
            raise ValueError("Observation interval lengths must match target_dates")
        if str(starts.tz) != str(times.tz) or str(ends.tz) != str(times.tz):
            raise ValueError("Target and observation timestamps must use the same timezone")
        if np.any(starts > ends):
            raise ValueError("source_start must not follow source_end")
        if np.any(ends >= times):
            raise ValueError("Future or contemporaneous source observations are unavailable at target time")
    gap = pd.Timedelta(days=int(gap_days))
    blocks = np.array_split(np.arange(len(unique_dates)), int(n_splits) + 1)
    folds = []
    for fold_number, block in enumerate(blocks[1:]):
        validation_dates = unique_dates.take(block)
        validation = np.flatnonzero(dates.isin(validation_dates))
        start = times.take(validation).min()
        training_mask = np.asarray(times < start - gap)
        # Date grouping must not be defeated by intraday label timestamps.
        training_mask &= np.asarray(dates < validation_dates.min())
        if ends is not None:
            # A horizon greater than one day can place validation's forecast
            # origin before otherwise admissible training label timestamps.
            training_mask &= np.asarray(times < ends.take(validation).min() - gap)
        if starts is not None and ends is not None and purge_overlapping_features:
            observation_cutoff = starts.take(validation).min() - gap
            training_mask &= np.asarray(ends < observation_cutoff)
        training = np.flatnonzero(training_mask)
        if not len(training) or not len(validation):
            raise ValueError(
                f"Temporal fold {fold_number} is empty after gap/purge: "
                f"train={len(training)}, validation={len(validation)}. "
                "Provide more historical dates, reduce n_splits/gap_days, "
                "or explicitly disable overlap purging if appropriate."
            )
        folds.append((training, validation))
    return folds
