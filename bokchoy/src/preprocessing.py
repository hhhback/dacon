"""Source-specific sensor features with persisted schemas and case boundaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_numeric_dtype
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from .config import ExperimentConfig
from .data import PreparedCase, RawCase, RESERVED_SENSOR_COLUMNS, TARGET_COLUMN, TIME_COLUMN, parse_times, read_csv


FEATURE_COLUMNS = [
    "시간", "내부온도관측치", "내부습도관측치", "CO2관측치", "EC관측치",
    "외부온도관측치", "외부습도관측치", "펌프상태", "펌프작동남은시간",
    "최근분무량", "일간누적분무량", "냉방상태", "냉방작동남은시간",
    "난방상태", "난방작동남은시간", "내부유동팬상태", "내부유동팬작동남은시간",
    "외부환기팬상태", "외부환기팬작동남은시간", "화이트 LED상태",
    "화이트 LED작동남은시간", "화이트 LED동작강도", "레드 LED상태",
    "레드 LED작동남은시간", "레드 LED동작강도", "블루 LED상태",
    "블루 LED작동남은시간", "블루 LED동작강도", "카메라상태",
    "냉방온도", "난방온도", "기준온도", "난방부하", "냉방부하",
    "총추정광량", "백색광추정광량", "적색광추정광량", "청색광추정광량",
]
CANONICAL_EXPERIMENTS = {"baseline", "tutorial", "sliding_weather", "neighbors"}
CONSTANT_DROPS = ["펌프상태", "난방상태", "난방작동남은시간"]
EXTERNAL_DROPS = ["외부온도관측치", "외부습도관측치"]
COMMON_DROPS = ["내부유동팬상태", "내부유동팬작동남은시간", "난방상태", "난방작동남은시간"]


def mask_iqr(values: pd.DataFrame, weight: float) -> pd.DataFrame:
    """Replace per-column observations outside the source IQR bounds with NaN."""
    lower, upper = values.quantile(0.25), values.quantile(0.75)
    spread = (upper - lower) * weight
    return values.mask(values.lt(lower - spread) | values.gt(upper + spread))


def fill_values(values: pd.DataFrame, method: str) -> pd.DataFrame:
    """Apply one source missing-value strategy within a single case."""
    if method == "bfill":
        return values.bfill()
    if method == "ffill":
        return values.ffill()
    if method == "interpolate":
        return values.interpolate(method="linear")
    raise ValueError(f"Unknown missing strategy: {method}")


def _finite(frame: pd.DataFrame, context: str) -> None:
    """Fail with feature names instead of allowing downstream NaN losses."""
    values = frame.to_numpy(dtype=np.float64)
    bad = ~np.isfinite(values)
    if bad.any():
        columns = frame.columns[np.any(bad, axis=0)].tolist()
        raise ValueError(f"Unresolved missing/nonfinite features in {context}: {columns}")


def as_float32(values: np.ndarray, context: str) -> np.ndarray:
    """Convert finite real values without silently overflowing float32."""
    array = np.asarray(values)
    if (not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array)
            or not np.isfinite(array).all() or np.any(np.abs(array) > np.finfo(np.float32).max)):
        raise ValueError(f"Values exceed finite float32 range in {context}")
    with np.errstate(over="raise", invalid="raise"):
        converted = array.astype(np.float32, copy=False)
    if not np.isfinite(converted).all():
        raise ValueError(f"Nonfinite float32 values in {context}")
    return converted


def _seasons(month: pd.Series, frame: pd.DataFrame) -> None:
    """Add the four original inclusive calendar-season indicators in place."""
    frame["spring"] = month.between(3, 5).astype(int)
    frame["summer"] = month.between(6, 8).astype(int)
    frame["fall"] = month.between(9, 11).astype(int)
    frame["winter"] = ((month >= 12) | (month <= 2)).astype(int)


def load_weather(path: str | Path, config: ExperimentConfig) -> pd.DataFrame:
    """Load the supplied daily weather file without generating missing data.

    The original CP949 file is external to the code attachment. Exactly one row
    per date is required; hourly data must be aggregated by its owner first.
    """
    frame = read_csv(Path(path).expanduser(), config.weather_encoding)
    column = config.weather_time_column
    if column not in frame:
        raise ValueError(f"Weather file needs date column {column!r}")
    dates = parse_times(frame.pop(column), "weather dates").dt.normalize()
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Weather dates must be nonempty and unique (one row per day)")
    frame.index = pd.DatetimeIndex(dates, name="weather_date")
    # Source creates these merge keys. They are already present on sensor rows.
    frame = frame.drop(columns=[c for c in ("year", "month", "day") if c in frame])
    return frame


class SensorPreprocessor:
    """Produce source-specific daily tensors or tabular rows.

    Schema discovery uses training files only. A persisted feature order is
    reused for inference; test CSV dtypes never change training dimensions.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.feature_names_: list[str] = []
        self.sensor_columns_: list[str] = []
        self.constant_columns_: list[str] = []
        self._fitted = False

    def _discover(self, cases: list[RawCase]) -> None:
        if not cases:
            raise ValueError("No cases to fit")
        if self.config.experiment in CANONICAL_EXPERIMENTS:
            self.sensor_columns_ = FEATURE_COLUMNS[1:]
            return
        common = set.intersection(*(set(c.frame.columns) for c in cases))
        if TIME_COLUMN not in common:
            raise ValueError(f"Every sensor CSV requires column {TIME_COLUMN!r}")
        drops = COMMON_DROPS if self.config.experiment != "flow_stacking" else []
        columns = sorted(common - {TIME_COLUMN, *drops, *RESERVED_SENSOR_COLUMNS})
        self.sensor_columns_ = []
        for name in columns:
            dtypes = [c.frame[name].dtype for c in cases]
            numeric = all(is_numeric_dtype(d) for d in dtypes)
            floating = any(is_float_dtype(d) for d in dtypes)
            if numeric and (self.config.feature_policy == "numeric" or floating):
                self.sensor_columns_.append(name)
        if not self.sensor_columns_:
            raise ValueError("No sensor features selected; check float columns or set feature_policy='numeric'")

    def _raw_features(self, case: RawCase) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
        frame = case.frame.copy()
        if TARGET_COLUMN in frame:
            raise ValueError(f"{case.case_id}: sensor input contains reserved target column {TARGET_COLUMN!r}")
        if self.config.experiment in CANONICAL_EXPERIMENTS:
            if len(frame.columns) != len(FEATURE_COLUMNS):
                raise ValueError(f"{case.case_id}: source schema needs {len(FEATURE_COLUMNS)} columns, got {len(frame.columns)}")
            if set(frame.columns) == set(FEATURE_COLUMNS):
                frame = frame[FEATURE_COLUMNS]
            elif getattr(self.config, "allow_positional_schema", False):
                # Several source files use alternate headers; source renamed by position.
                frame.columns = FEATURE_COLUMNS
            else:
                raise ValueError(
                    f"{case.case_id}: canonical sensor names do not match; "
                    "allow_positional_schema=True requires independently verified column order"
                )
        missing = set([TIME_COLUMN, *self.sensor_columns_]) - set(frame.columns)
        if missing:
            raise ValueError(f"{case.case_id}: missing saved sensor columns {sorted(missing)}")
        times = parse_times(frame[TIME_COLUMN], f"sensor {case.case_id}")
        values = frame[self.sensor_columns_].apply(pd.to_numeric, errors="raise")
        original_positions = np.arange(len(frame))
        offset = self.config.row_offsets.get(case.case_id, 0)
        if offset >= len(frame) and offset:
            raise ValueError(f"{case.case_id}: row offset {offset} removes every input row")
        # Baseline cuts the malformed prefix before interpolation.
        if offset:
            values = values.iloc[offset:].reset_index(drop=True)
            times = times.iloc[offset:].reset_index(drop=True)
            original_positions = original_positions[offset:]
        # The daily-median notebooks fill AFTER aggregation; other paths fill minutes.
        if self.config.experiment not in {"tutorial", "neighbors"}:
            values = fill_values(values, self.config.missing)
        if self.config.experiment == "flow_stacking" and self.config.input_iqr is not None:
            values = mask_iqr(values, self.config.input_iqr).bfill().ffill()
        keep = np.ones(len(values), dtype=bool)
        excluded = self.config.excluded_dates.get(case.case_id, [])
        if excluded:
            keep &= ~times.dt.strftime("%Y-%m-%d").isin(excluded).to_numpy()
        values = values.loc[keep].reset_index(drop=True)
        times = times.loc[keep].reset_index(drop=True)
        positions = original_positions[keep]
        if values.empty:
            raise ValueError(f"{case.case_id}: no rows remain after configured exclusions")
        if self.config.input_iqr is not None and self.config.experiment != "flow_stacking":
            # Do not backfill from another case, unlike the concatenated source frame.
            values = mask_iqr(values, self.config.input_iqr).bfill().ffill()
        return values, times, positions

    def _feature_table(self, case: RawCase, weather: pd.DataFrame | None) -> tuple[pd.DataFrame, bool]:
        cfg = self.config
        values, times, positions = self._raw_features(case)
        experiment = cfg.experiment
        if experiment in {"tutorial", "neighbors"}:
            shifted = times + pd.Timedelta(days=1)
            daily = values.groupby(pd.DatetimeIndex(shifted.dt.normalize()), sort=True).median(numeric_only=True)
            daily = fill_values(daily, cfg.missing)
            if experiment == "neighbors":
                daily = daily.bfill()
            daily["time"] = np.arange(len(daily))
            drops = list(CONSTANT_DROPS)
            if experiment == "tutorial":
                drops += EXTERNAL_DROPS
            else:
                daily["year"] = daily.index.year
                month = pd.Series(daily.index.month, index=daily.index)
                _seasons(month, daily)
            daily = daily.drop(columns=drops)
            return daily, True
        if experiment == "flow_stacking":
            # Rank precedes exclusions in the source; retain calendar position even
            # when an explicitly excluded leading day is absent from the model rows.
            all_days = pd.to_datetime(case.frame[TIME_COLUMN]).dt.normalize().drop_duplicates()
            ranks = {day: index + 1 for index, day in enumerate(all_days)}
            daily = values.groupby(pd.DatetimeIndex(times.dt.normalize()), sort=True).mean()
            daily["time_feature"] = [float(ranks[d]) for d in daily.index]
            return daily, False
        if experiment == "baseline":
            values = values.drop(columns=[*CONSTANT_DROPS, *EXTERNAL_DROPS])
        elif experiment == "y_log":
            values["day_time_feature"] = times.dt.normalize().rank(method="dense")
            values["min_time_feature"] = times.rank(method="dense")
        elif experiment == "sliding_weather":
            if weather is None:
                raise ValueError("sliding_weather requires --weather-csv (original external file)")
            shifted = times + pd.Timedelta(days=1)
            values = values.bfill()
            values["year"] = shifted.dt.year
            values["month"] = shifted.dt.month
            values["time"] = positions
            keys = pd.DatetimeIndex(shifted.dt.normalize())
            missing_dates = keys.unique().difference(weather.index)
            if len(missing_dates):
                raise ValueError(f"{case.case_id}: weather missing shifted dates {missing_dates.strftime('%Y-%m-%d').tolist()}")
            weather_values = weather.reindex(keys).reset_index(drop=True)
            collisions = set(values.columns) & set(weather_values.columns)
            if collisions:
                raise ValueError(f"Ambiguous sensor/weather feature names: {sorted(collisions)}")
            values = pd.concat([values, weather_values], axis=1)
            _seasons(shifted.dt.month, values)
            values = values.drop(columns=CONSTANT_DROPS)
            values = values.select_dtypes(include="number")
        values.index = pd.DatetimeIndex(times, name=TIME_COLUMN)
        return values, False

    def _prepare(self, case: RawCase, weather: pd.DataFrame | None, *, fit: bool) -> PreparedCase:
        frame, align_dates = self._feature_table(case, weather)
        if self.config.feature_columns is not None:
            absent = set(self.config.feature_columns) - set(frame.columns)
            if absent:
                raise ValueError(f"{case.case_id}: requested features not available: {sorted(absent)}")
            frame = frame[self.config.feature_columns]
        if not self.feature_names_:
            self.feature_names_ = frame.columns.tolist()
        absent = set(self.feature_names_) - set(frame.columns)
        if absent:
            raise ValueError(f"{case.case_id}: missing fitted features {sorted(absent)}")
        frame = frame[self.feature_names_]
        _finite(frame, case.case_id)
        template = case.template.copy()
        y = template[TARGET_COLUMN].to_numpy(dtype=np.float64).copy() if case.training else None
        if self.config.family == "deep":
            groups = list(frame.groupby(frame.index.normalize(), sort=True))
            bad = [(day.strftime("%Y-%m-%d"), len(group)) for day, group in groups
                   if len(group) != self.config.samples_per_day]
            if bad:
                raise ValueError(
                    f"{case.case_id}: each date needs {self.config.samples_per_day} rows; "
                    f"incomplete dates={bad}. Configure explicit row_offsets/excluded_dates."
                )
            if len(groups) != len(template):
                raise ValueError(f"{case.case_id}: {len(groups)} sensor days != {len(template)} target/template rows")
            X = np.stack([as_float32(group.to_numpy(dtype=np.float64), case.case_id) for _, group in groups])
        else:
            if align_dates:
                target_dates = pd.DatetimeIndex(pd.to_datetime(template[TIME_COLUMN]).dt.normalize())
                missing = target_dates.difference(frame.index)
                if len(missing):
                    raise ValueError(f"{case.case_id}: no sensor day + 1 for target dates {missing.strftime('%Y-%m-%d').tolist()}")
                frame = frame.reindex(target_dates)
            elif len(frame) != len(template):
                raise ValueError(f"{case.case_id}: {len(frame)} aggregated days != {len(template)} targets")
            X = frame.to_numpy(dtype=np.float64)
        if y is not None and self.config.target_outlier_iqr is not None:
            cleaned = mask_iqr(pd.DataFrame({TARGET_COLUMN: y}), self.config.target_outlier_iqr)
            # Per-case interpolation; endpoints use only this case's observations.
            y = cleaned.interpolate().bfill().ffill()[TARGET_COLUMN].to_numpy(dtype=np.float64)
        if y is not None and not np.isfinite(y).all():
            raise ValueError(f"Unresolved target missingness in {case.case_id}")
        return PreparedCase(case.case_id, X, y, template)

    def fit_transform(self, cases: list[RawCase], weather: pd.DataFrame | None = None) -> list[PreparedCase]:
        """Learn a stable schema and prepare training cases once.

        Args:
            cases: Training input/label pairs.
            weather: Daily weather table for the weather experiment only.

        Returns:
            Cases retaining their own target row counts and ordering.
        """
        if not cases or not all(c.training for c in cases):
            raise ValueError("fit_transform requires labeled training cases")
        self.feature_names_, self.constant_columns_, self._fitted = [], [], False
        self._discover(cases)
        prepared = [self._prepare(c, weather, fit=True) for c in cases]
        if self.config.experiment == "flow_stacking":
            # Source removed minute-level constants. Check minute values, not daily
            # means, so varying sensors with equal daily means remain available.
            extrema = []
            for case in cases:
                minute, _, _ = self._raw_features(case)
                extrema.append((minute.min(), minute.max()))
            for column in self.feature_names_:
                if column == "time_feature":
                    continue
                low = min(float(pair[0][column]) for pair in extrema)
                high = max(float(pair[1][column]) for pair in extrema)
                if low == high:
                    self.constant_columns_.append(column)
            keep = [i for i, c in enumerate(self.feature_names_) if c not in self.constant_columns_]
            self.feature_names_ = [self.feature_names_[i] for i in keep]
            for case in prepared:
                case.X = case.X[:, keep]
        if not self.feature_names_:
            raise ValueError("No model features remain")
        self._fitted = True
        return prepared

    def transform(self, cases: list[RawCase], weather: pd.DataFrame | None = None) -> list[PreparedCase]:
        """Prepare inference cases using only the stored training schema."""
        if not self._fitted:
            raise ValueError("Preprocessor is not fitted")
        if not cases:
            raise ValueError("No cases to transform")
        return [self._prepare(c, weather, fit=False) for c in cases]


class TensorScaler:
    """Fit a sensor scaler incrementally over days and reuse it at inference."""

    def __init__(self, method: str = "standard") -> None:
        if method not in {"none", "standard", "minmax", "robust"}:
            raise ValueError(f"Unknown scaler: {method}")
        self.method = method
        self.scaler: Any = None
        self.n_features_: int | None = None

    def fit(self, arrays: list[np.ndarray]) -> TensorScaler:
        """Fit on one or more (days, minutes, sensors) arrays.

        Standard/MinMax use partial_fit to avoid concatenating every case.
        RobustScaler needs the complete sample matrix to compute exact quantiles.
        """
        if not arrays or any(a.ndim != 3 or not a.size for a in arrays):
            raise ValueError("Scaler requires nonempty 3D case arrays")
        self.n_features_ = arrays[0].shape[-1]
        if any(a.shape[-1] != self.n_features_ or not np.isfinite(a).all() for a in arrays):
            raise ValueError("Invalid or inconsistent sensor arrays")
        factories = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
        self.scaler = factories[self.method]() if self.method != "none" else None
        if self.method == "robust":
            self.scaler.fit(np.concatenate([a.reshape(-1, self.n_features_) for a in arrays]))
        elif self.scaler is not None:
            for array in arrays:
                self.scaler.partial_fit(array.reshape(-1, self.n_features_))
        return self

    def transform(self, array: np.ndarray) -> np.ndarray:
        """Transform a daily sensor tensor without changing its layout."""
        if self.n_features_ is None:
            raise ValueError("Scaler is not fitted")
        if array.ndim != 3 or array.shape[-1] != self.n_features_ or not np.isfinite(array).all():
            raise ValueError("Inference tensor does not match scaler schema")
        if self.scaler is None:
            return as_float32(array, "unscaled sensor tensor")
        transformed = self.scaler.transform(array.reshape(-1, self.n_features_)).reshape(array.shape)
        return as_float32(transformed, "scaled sensor tensor")
