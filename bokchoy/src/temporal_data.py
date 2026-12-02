"""Dated samples and train-only preprocessing for chronological evaluation.

This module is deliberately separate from the notebook reproduction path.
Labels never participate in feature fitting, validation values never determine
IQR bounds/medians/scaler parameters, and filling only moves forward in time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_numeric_dtype
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from .config import ExperimentConfig
from .data import (
    RawCase, RESERVED_SENSOR_COLUMNS, TARGET_COLUMN, TIME_COLUMN,
    parse_times, validate_case_id,
)
from .preprocessing import (
    CANONICAL_EXPERIMENTS, COMMON_DROPS, CONSTANT_DROPS, EXTERNAL_DROPS,
    FEATURE_COLUMNS, as_float32,
)


@dataclass
class DailySample:
    """One dated observation day and its optional target/template row.

    ``frame`` contains minute features on an explicit DatetimeIndex. Builder
    derived calendar/rank fields are already included. History-only days have
    ``row_index=None`` and ``y=None``; their observations can supply past context.
    ``index`` is the stable position in the globally chronological sample list.
    """

    index: int
    case_id: str
    row_index: int | None
    target_time: pd.Timestamp
    source_start: pd.Timestamp
    source_end: pd.Timestamp
    frame: pd.DataFrame
    y: float | None


def _validate_frame_columns(frame: pd.DataFrame, context: str) -> None:
    names = list(frame.columns)
    if (not names or len(set(names)) != len(names)
            or any(not isinstance(name, str) or not name or name != name.strip() for name in names)):
        raise ValueError(f"Empty, duplicate, or whitespace column names in {context}")


def _canonical_frame(case: RawCase, cfg: ExperimentConfig) -> pd.DataFrame:
    _validate_frame_columns(case.frame, case.case_id)
    if TARGET_COLUMN in case.frame:
        raise ValueError(f"{case.case_id}: sensor input contains reserved target column {TARGET_COLUMN!r}")
    frame = case.frame.copy()
    if cfg.experiment in CANONICAL_EXPERIMENTS:
        if len(frame.columns) != len(FEATURE_COLUMNS):
            raise ValueError(f"{case.case_id}: canonical sensor schema needs {len(FEATURE_COLUMNS)} columns")
        if set(frame.columns) == set(FEATURE_COLUMNS):
            frame = frame[FEATURE_COLUMNS]
        elif cfg.allow_positional_schema:
            frame.columns = FEATURE_COLUMNS
        else:
            raise ValueError(
                f"{case.case_id}: canonical sensor names do not match; positional "
                "renaming requires allow_positional_schema=True and verified order"
            )
    if TIME_COLUMN not in frame:
        raise ValueError(f"{case.case_id}: missing timestamp column {TIME_COLUMN!r}")
    return frame


def _season_values(month: int) -> dict[str, float]:
    return {
        "spring": float(3 <= month <= 5), "summer": float(6 <= month <= 8),
        "fall": float(9 <= month <= 11), "winter": float(month >= 12 or month <= 2),
    }


def _check_weather(weather: pd.DataFrame | None) -> pd.DataFrame:
    if weather is None:
        raise ValueError("sliding_weather requires an external daily weather table")
    _validate_frame_columns(weather, "weather features")
    if not isinstance(weather.index, pd.DatetimeIndex) or weather.index.tz is not None:
        raise ValueError("Weather requires a timezone-naive DatetimeIndex")
    if weather.index.hasnans or weather.index.normalize().duplicated().any():
        raise ValueError("Weather requires exactly one row per date")
    if not weather.index.equals(weather.index.normalize()):
        raise ValueError("Weather index must contain normalized daily dates")
    leaked = set(weather.columns) & RESERVED_SENSOR_COLUMNS
    if leaked:
        raise ValueError(f"Weather contains reserved target/metadata columns: {sorted(leaked)}")
    return weather


def build_daily_samples(
    cases: Iterable[RawCase],
    config: ExperimentConfig,
    weather: pd.DataFrame | None = None,
) -> list[DailySample]:
    """Validate the exact observation grid and map days to explicit target dates.

    Args:
        cases: Sensor files with label or prediction-row templates; a one-pass
            iterator avoids retaining all raw CSV frames while daily copies are
            built. Every target
            must map to ``sensor_date + forecast_horizon_days``. Additional
            sensor dates are retained as unlabeled history.
        config: Temporal experiment configuration. The observation grid spans
            24 hours: samples_per_day * sample_period_minutes == 1440.
        weather: Optional external weather table. Temporal weather joins the
            observed source date minus weather_lag_days, never a future day.

    Returns:
        Samples globally ordered by target timestamp, then case ID. Case-local
        original template row indices remain intact.

    Raises:
        ValueError: A grid, date alignment, schema, or observation is invalid.
    """
    if not cases:
        raise ValueError("No cases supplied to temporal sample builder")
    if config.samples_per_day * config.sample_period_minutes != 1440:
        raise ValueError("Temporal observations must span an exact 24-hour grid")
    if config.forecast_horizon_days < 1:
        raise ValueError("Temporal forecast_horizon_days must be at least 1")
    if config.weather_lag_days < 0:
        raise ValueError("weather_lag_days cannot look forward")
    weather = _check_weather(weather) if config.experiment == "sliding_weather" else weather
    output: list[DailySample] = []
    seen_case_ids: set[str] = set()
    step = pd.Timedelta(minutes=config.sample_period_minutes)
    horizon = pd.Timedelta(days=config.forecast_horizon_days)
    for case in cases:
        validate_case_id(case.case_id)
        if case.case_id.casefold() in seen_case_ids:
            raise ValueError("Duplicate temporal case IDs")
        seen_case_ids.add(case.case_id.casefold())
        frame = _canonical_frame(case, config)
        times = parse_times(frame[TIME_COLUMN], f"sensor {case.case_id}")
        _validate_frame_columns(case.template, f"target {case.case_id}")
        if TIME_COLUMN not in case.template:
            raise ValueError(f"{case.case_id}: target/template needs {TIME_COLUMN!r}")
        targets = parse_times(case.template[TIME_COLUMN], f"target {case.case_id}")
        if targets.dt.normalize().duplicated().any():
            raise ValueError(f"{case.case_id}: duplicate target dates")
        labels: np.ndarray | None = None
        if case.training:
            if TARGET_COLUMN not in case.template:
                raise ValueError(f"{case.case_id}: training targets require rate values")
            labels = pd.to_numeric(case.template[TARGET_COLUMN], errors="raise").to_numpy(dtype=np.float64)
            if not np.isfinite(labels).all():
                raise ValueError(f"{case.case_id}: training targets must be finite")
        target_rows = {time.normalize(): (index, time) for index, time in enumerate(targets)}
        offset = config.row_offsets.get(case.case_id, 0)
        if offset >= len(frame):
            raise ValueError(f"{case.case_id}: row offset removes every observation")
        keep = np.arange(len(frame)) >= offset
        excluded = set(config.excluded_dates.get(case.case_id, []))
        if excluded:
            keep &= ~times.dt.strftime("%Y-%m-%d").isin(excluded).to_numpy()
        positions = np.flatnonzero(keep)
        frame = frame.loc[keep].reset_index(drop=True)
        times = times.loc[keep].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"{case.case_id}: no rows remain after exclusions")
        days = pd.DatetimeIndex(times.dt.normalize().drop_duplicates())
        if len(days) > 1 and not np.all(np.diff(days.asi8) == pd.Timedelta(days=1).value):
            raise ValueError(f"{case.case_id}: nonconsecutive sensor dates; do not silently bridge missing days")
        source_columns = [c for c in frame if c != TIME_COLUMN and c not in RESERVED_SENSOR_COLUMNS]
        if config.experiment in {"dl", "sliding", "y_log"}:
            source_columns = [c for c in source_columns if c not in COMMON_DROPS]
        if config.experiment in {"baseline", "tutorial"}:
            source_columns = [c for c in source_columns if c not in {*CONSTANT_DROPS, *EXTERNAL_DROPS}]
        elif config.experiment in {"neighbors", "sliding_weather"}:
            source_columns = [c for c in source_columns if c not in CONSTANT_DROPS]
        if config.feature_columns is not None and config.experiment not in CANONICAL_EXPERIMENTS:
            # An explicit schema can intentionally omit unrelated text metadata.
            source_columns = [c for c in source_columns if c in config.feature_columns]
        values = frame[source_columns].apply(pd.to_numeric, errors="raise")
        if values.empty or np.isinf(values.to_numpy(dtype=np.float64)).any():
            raise ValueError(f"{case.case_id}: sensor features are empty or contain infinity")
        values.index = pd.DatetimeIndex(times, name=TIME_COLUMN)
        seen_targets: set[pd.Timestamp] = set()
        for day_number, source_date in enumerate(days):
            mask = times.dt.normalize().eq(source_date).to_numpy()
            observed_times = pd.DatetimeIndex(times.loc[mask])
            expected = pd.date_range(source_date, periods=config.samples_per_day, freq=step)
            if not observed_times.equals(expected):
                raise ValueError(
                    f"{case.case_id} {source_date.date()}: expected {config.samples_per_day} "
                    f"observations on the midnight-to-midnight {config.sample_period_minutes}-minute grid"
                )
            target_date = source_date + horizon
            row_index, target_time = target_rows.get(target_date, (None, target_date))
            if row_index is not None:
                seen_targets.add(target_date)
            day_frame = values.loc[mask].copy()
            source_start = observed_times[0]
            source_end = observed_times[-1]
            experiment = config.experiment
            if experiment in {"tutorial", "neighbors"}:
                day_frame["time"] = float(day_number)
                if experiment == "neighbors":
                    day_frame["year"] = float(target_date.year)
                    for name, value in _season_values(target_date.month).items():
                        day_frame[name] = value
            elif experiment == "flow_stacking":
                day_frame["time_feature"] = float(day_number + 1)
            elif experiment == "y_log":
                day_frame["day_time_feature"] = float(day_number + 1)
                day_frame["min_time_feature"] = np.flatnonzero(mask).astype(np.float64) + 1.0
            elif experiment == "sliding_weather":
                weather_date = source_date - pd.Timedelta(days=config.weather_lag_days)
                if weather_date not in weather.index:
                    raise ValueError(f"{case.case_id}: weather missing observed date {weather_date.date()}")
                day_frame["year"] = float(target_date.year)
                day_frame["month"] = float(target_date.month)
                day_frame["time"] = positions[mask].astype(np.float64)
                numeric_weather = weather.select_dtypes(include="number")
                collisions = set(day_frame) & set(numeric_weather)
                if collisions:
                    raise ValueError(f"Ambiguous sensor/weather feature names: {sorted(collisions)}")
                for name in numeric_weather:
                    day_frame[name] = float(numeric_weather.at[weather_date, name])
                for name, value in _season_values(target_date.month).items():
                    day_frame[name] = value
                # A daily weather aggregate is available only after that whole
                # calendar day. This is a day-based contract, not feed latency.
                weather_end = weather_date + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
                source_start = min(source_start, weather_date)
                source_end = max(source_end, weather_end)
            if not source_end < target_time:
                raise ValueError(f"{case.case_id}: feature observations must precede target_time")
            if np.isinf(day_frame.to_numpy(dtype=np.float64)).any():
                raise ValueError(f"{case.case_id}: derived/weather features contain infinity")
            output.append(DailySample(
                -1, case.case_id, row_index, pd.Timestamp(target_time), source_start, source_end,
                day_frame, float(labels[row_index]) if row_index is not None and labels is not None else None,
            ))
        missing_targets = set(target_rows) - seen_targets
        if missing_targets:
            missing_text = sorted(day.strftime("%Y-%m-%d") for day in missing_targets)
            raise ValueError(f"{case.case_id}: no aligned sensor day for target dates {missing_text}")
    if not output:
        raise ValueError("No cases supplied to temporal sample builder")
    output.sort(key=lambda sample: (sample.target_time, sample.case_id, sample.source_start))
    for index, sample in enumerate(output):
        sample.index = index
    return output


@dataclass
class _ColumnwiseRobustScaler:
    """RobustScaler statistics fitted exactly one feature vector at a time."""

    center_: np.ndarray
    scale_: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.center_) / self.scale_


class TemporalPreprocessor:
    """Fit schema, IQR, median fallback and scaling only on supplied train days.

    Sensor statistics never inspect sample labels. Transforming a chronological
    prefix is invariant to adding or changing later observations, because no
    backfill, interpolation from future values, or transform-time fitting occurs.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.feature_names_: list[str] = []
        self.constant_columns_: list[str] = []
        self.lower_bounds_: dict[str, float] = {}
        self.upper_bounds_: dict[str, float] = {}
        self.medians_: dict[str, float] = {}
        self.scaler_: Any = None
        self.fitted_ = False

    @property
    def _deep(self) -> bool:
        return self.config.family == "deep"

    def _validate_samples(self, samples: list[DailySample]) -> None:
        if not samples:
            raise ValueError("Temporal preprocessor needs nonempty samples")
        keys = set()
        for sample in samples:
            validate_case_id(sample.case_id)
            key = (sample.case_id, sample.source_start)
            if key in keys:
                raise ValueError("Duplicate case/source day in temporal samples")
            keys.add(key)
            _validate_frame_columns(sample.frame, sample.case_id)
            if not sample.source_start <= sample.source_end < sample.target_time:
                raise ValueError("Temporal source observations must precede the target")
            if not isinstance(sample.frame.index, pd.DatetimeIndex) or sample.frame.index.tz is not None:
                raise ValueError("Temporal sample frame needs a timezone-naive DatetimeIndex")
            if (sample.frame.index.hasnans or not sample.frame.index.is_unique
                    or not sample.frame.index.is_monotonic_increasing
                    or len(sample.frame) != self.config.samples_per_day):
                raise ValueError("Temporal sample rows do not match the chronological day grid")
            if sample.frame.index[0] < sample.source_start or sample.frame.index[-1] > sample.source_end:
                raise ValueError("Temporal sample timestamps exceed declared observation bounds")

    def _discover(self, samples: list[DailySample]) -> list[str]:
        common = set.intersection(*(set(sample.frame.columns) for sample in samples))
        common -= {TIME_COLUMN, *RESERVED_SENSOR_COLUMNS}
        canonical = self.config.experiment in CANONICAL_EXPERIMENTS
        order = [name for name in samples[0].frame if name in common] if canonical else sorted(common)
        features = []
        for name in order:
            dtypes = [sample.frame[name].dtype for sample in samples]
            if all(is_numeric_dtype(dtype) for dtype in dtypes) and (
                canonical or self.config.feature_policy == "numeric" or any(is_float_dtype(dtype) for dtype in dtypes)
            ):
                features.append(name)
        if self.config.feature_columns is not None:
            missing = set(self.config.feature_columns) - set(features)
            if missing:
                raise ValueError(f"Requested temporal features unavailable in fit schema: {sorted(missing)}")
            features = list(self.config.feature_columns)
        if not features:
            raise ValueError("No numeric temporal features remain in the training schema")
        return features

    def _iter_clean(
        self, samples: list[DailySample], columns: list[str] | None = None,
    ) -> Iterator[tuple[int, np.ndarray]]:
        columns = self.feature_names_ if columns is None else columns
        medians = np.asarray([self.medians_[name] for name in columns], dtype=np.float64)
        lower = np.asarray([self.lower_bounds_.get(name, -np.inf) for name in columns], dtype=np.float64)
        upper = np.asarray([self.upper_bounds_.get(name, np.inf) for name in columns], dtype=np.float64)
        previous: dict[str, np.ndarray] = {}
        ordered = sorted(enumerate(samples), key=lambda pair: (pair[1].case_id, pair[1].source_start))
        for position, sample in ordered:
            missing = set(columns) - set(sample.frame)
            if missing:
                raise ValueError(f"{sample.case_id}: missing fitted temporal features {sorted(missing)}")
            values = sample.frame[columns].to_numpy(dtype=np.float64, copy=True)
            if np.isinf(values).any():
                raise ValueError(f"{sample.case_id}: infinite temporal observations")
            values[(values < lower) | (values > upper)] = np.nan
            first_missing = np.isnan(values[0])
            seed = previous.get(sample.case_id, medians)
            values[0, first_missing] = seed[first_missing]
            row_indices = np.where(~np.isnan(values), np.arange(len(values))[:, None], 0)
            np.maximum.accumulate(row_indices, axis=0, out=row_indices)
            values = values[row_indices, np.arange(len(columns))]
            if not np.isfinite(values).all():
                raise ValueError(f"{sample.case_id}: nonfinite values remain after causal imputation")
            previous[sample.case_id] = values[-1].copy()
            yield position, values

    def _aggregate(self, values: np.ndarray) -> np.ndarray:
        if self._deep:
            return values
        if self.config.experiment in {"tutorial", "neighbors"}:
            return np.median(values, axis=0, keepdims=True)
        return np.mean(values, axis=0, keepdims=True)

    def fit(self, samples: list[DailySample]) -> TemporalPreprocessor:
        """Learn train-only statistics; no y/target values are examined.

        Exact IQR and median vectors are built one feature at a time. Standard
        and MinMax scalers consume cleaned days incrementally. Robust scaling
        likewise computes exact per-feature statistics without one full matrix.
        """
        self.fitted_ = False
        self._validate_samples(samples)
        self.feature_names_ = self._discover(samples)
        self.constant_columns_ = []
        self.lower_bounds_, self.upper_bounds_, self.medians_ = {}, {}, {}
        derived = {"time", "year", "month", "spring", "summer", "fall", "winter", "time_feature",
                   "day_time_feature", "min_time_feature"}
        for name in self.feature_names_:
            vector = np.concatenate([sample.frame[name].to_numpy(dtype=np.float64) for sample in samples])
            if np.isinf(vector).any():
                raise ValueError(f"Infinite training observations for feature {name!r}")
            finite = vector[np.isfinite(vector)]
            if not len(finite):
                raise ValueError(f"All training observations are missing for feature {name!r}")
            if self.config.input_iqr is not None and name not in derived:
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        q25, q75 = np.quantile(finite, [0.25, 0.75])
                        spread = (q75 - q25) * self.config.input_iqr
                        lower, upper = float(q25 - spread), float(q75 + spread)
                except FloatingPointError as exc:
                    raise ValueError(f"IQR bound overflow for temporal feature {name!r}") from exc
                if not np.isfinite([lower, upper]).all():
                    raise ValueError(f"Nonfinite temporal IQR bounds for feature {name!r}")
                self.lower_bounds_[name], self.upper_bounds_[name] = lower, upper
                finite = finite[(finite >= lower) & (finite <= upper)]
            if not len(finite):
                raise ValueError(f"No inlier training observations for feature {name!r}")
            self.medians_[name] = float(np.median(finite))
            if not np.isfinite(self.medians_[name]):
                raise ValueError(f"Median overflow for temporal feature {name!r}")
            if self.config.experiment == "flow_stacking" and name != "time_feature" and finite.min() == finite.max():
                self.constant_columns_.append(name)
        self.feature_names_ = [name for name in self.feature_names_ if name not in self.constant_columns_]
        if not self.feature_names_:
            raise ValueError("No nonconstant temporal features remain")
        self.scaler_ = None
        method = self.config.scaler
        if method in {"standard", "minmax"}:
            self.scaler_ = StandardScaler() if method == "standard" else MinMaxScaler()
            with np.errstate(over="raise", invalid="raise"):
                try:
                    for _, values in self._iter_clean(samples):
                        self.scaler_.partial_fit(self._aggregate(values))
                except FloatingPointError as exc:
                    raise ValueError("Temporal scaler statistics overflowed; inspect sensor magnitudes") from exc
            for attribute in ("mean_", "var_", "scale_", "min_", "data_min_", "data_max_"):
                value = getattr(self.scaler_, attribute, None)
                if value is not None and not np.isfinite(value).all():
                    raise ValueError("Temporal scaler has nonfinite fitted statistics")
        elif method == "robust":
            centers, scales = [], []
            for name in self.feature_names_:
                column = np.concatenate([self._aggregate(values) for _, values in self._iter_clean(samples, [name])])
                scaler = RobustScaler().fit(column)
                centers.append(scaler.center_[0])
                scales.append(scaler.scale_[0])
            if not np.isfinite(centers).all() or not np.isfinite(scales).all():
                raise ValueError("Temporal robust-scaler statistics overflowed")
            self.scaler_ = _ColumnwiseRobustScaler(np.asarray(centers), np.asarray(scales))
        elif method != "none":
            raise ValueError(f"Unknown temporal scaler {method!r}")
        self.fitted_ = True
        return self

    def transform(self, samples: list[DailySample]) -> np.ndarray:
        """Return finite model inputs in the caller's original sample order.

        Include the available same-case prefix when forward-fill continuity is
        needed. Omitting it uses the saved training median for leading gaps;
        this method never reads a saved future observation or a target value.
        """
        if not self.fitted_:
            raise ValueError("TemporalPreprocessor is not fitted")
        self._validate_samples(samples)
        shape = ((len(samples), self.config.samples_per_day, len(self.feature_names_)) if self._deep
                 else (len(samples), len(self.feature_names_)))
        dtype = np.float32 if self._deep else np.float64
        required = int(np.prod(shape)) * np.dtype(dtype).itemsize
        budget = float(getattr(self.config, "max_tensor_mb", 2048)) * 1024**2
        if required > budget:
            raise ValueError(f"Temporal tensor requires {required / 1024**2:.1f} MiB, above max_tensor_mb")
        output = np.empty(shape, dtype=dtype)
        for position, values in self._iter_clean(samples):
            values = self._aggregate(values)
            if self.scaler_ is not None:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    try:
                        values = self.scaler_.transform(values)
                    except FloatingPointError as exc:
                        raise ValueError("Scaled temporal observations overflowed") from exc
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite transformed temporal observations")
            output[position] = as_float32(values, "temporal inputs") if self._deep else values.reshape(-1)
        return output
