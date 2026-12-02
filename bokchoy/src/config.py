"""Named experiment presets replacing duplicated notebook cells."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any
import json
import math


EXPERIMENTS = (
    "baseline", "dl", "sliding", "sliding_weather", "y_log",
    "tutorial", "flow_stacking", "neighbors",
)

KNOWN_EXCLUSIONS = {
    "CASE_43": ["2022-03-21"],
    "TEST_04": ["2022-01-27", "2022-01-28", "2022-01-29"],
}


@dataclass
class ExperimentConfig:
    """Serializable model, preprocessing, and training configuration.

    All paths are supplied to the CLI. The known case corrections below are
    dataset rules from the source, not machine-dependent filesystem paths.
    """

    experiment: str = "dl"
    protocol: str = "temporal"
    model: str = "textcnn1d"
    samples_per_day: int = 1440
    seed: int = 1011
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.0003
    decay_steps: int = 1000
    patience: int = 10
    folds: int = 10
    validation_cases: int = 6
    cv_mode: str = "case"
    scaler: str = "standard"
    scaling_scope: str = "train"
    missing: str = "bfill"
    feature_policy: str = "float"
    feature_columns: list[str] | None = None
    input_iqr: float | None = None
    target_iqr: float | None = None
    target_clip: str = "both"
    target_outlier_iqr: float | None = None
    target_transform: str = "log1p"
    window_width: int = 1
    window_layout: str = "notebook"
    window_scope: str = "case"
    excluded_dates: dict[str, list[str]] = field(default_factory=dict)
    row_offsets: dict[str, int] = field(default_factory=dict)
    weather_encoding: str = "cp949"
    weather_time_column: str = "일시"
    best_n: int = 3
    model_names: list[str] | None = None
    n_jobs: int = 1
    deterministic: bool = False
    neighbor_k: int = 5
    neighbor_drop_top: int = 6
    temporal_folds: int = 3
    inner_folds: int = 3
    gap_days: int = 0
    purge_overlap: bool = True
    sample_period_minutes: int = 1
    forecast_horizon_days: int = 1
    weather_lag_days: int = 0
    allow_positional_schema: bool = False
    max_tensor_mb: int = 1024
    refit_full: bool = True

    @property
    def family(self) -> str:
        """Return the execution family for this source experiment."""
        if self.experiment in {"tutorial", "flow_stacking"}:
            return "stacking"
        if self.experiment == "neighbors":
            return "neighbors"
        return "deep"

    def validate(self) -> None:
        """Reject invalid or incompatible settings before reading data."""
        if self.experiment not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment: {self.experiment!r}")
        choices = {
            "protocol": {"temporal", "legacy"},
            "model": {"conv1d", "textcnn1d", "textcnn2d", "bilstm", "stacking", "neighbors"},
            "cv_mode": {"case", "kfold", "temporal"},
            "scaler": {"none", "standard", "minmax", "robust"},
            "scaling_scope": {"train", "fold"},
            "missing": {"bfill", "ffill", "interpolate"},
            "feature_policy": {"float", "numeric"},
            "target_clip": {"both", "lower"},
            "target_transform": {"identity", "log1p"},
            "window_layout": {"notebook", "channels"},
            "window_scope": {"case", "fold"},
        }
        for key, allowed in choices.items():
            if not isinstance(getattr(self, key), str) or getattr(self, key) not in allowed:
                raise ValueError(f"{key} must be one of {sorted(allowed)}")
        expected = {"stacking": "stacking", "neighbors": "neighbors"}
        if self.family in expected and self.model != expected[self.family]:
            raise ValueError(f"{self.experiment} requires model={expected[self.family]!r}")
        if self.family == "deep" and self.model in {"stacking", "neighbors"}:
            raise ValueError("A deep experiment needs a deep model.")
        for key in ("samples_per_day", "epochs", "batch_size", "decay_steps", "folds",
                    "validation_cases", "window_width", "best_n", "neighbor_k", "temporal_folds",
                    "inner_folds", "sample_period_minutes", "forecast_horizon_days", "max_tensor_mb"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.folds < 2:
            raise ValueError("folds must be at least 2")
        if self.inner_folds < 2:
            raise ValueError("inner_folds must be at least 2 for independent inner selection")
        for key in ("gap_days", "weather_lag_days"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if type(self.patience) is not int or self.patience < 0:
            raise ValueError("patience must be a nonnegative integer")
        if type(self.neighbor_drop_top) is not int or self.neighbor_drop_top < 0:
            raise ValueError("neighbor_drop_top must be a nonnegative integer")
        if type(self.n_jobs) is not int or (self.n_jobs != -1 and self.n_jobs < 1):
            raise ValueError("n_jobs must be -1 or a positive integer")
        for key in ("deterministic", "purge_overlap", "allow_positional_schema", "refit_full"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be a boolean")
        for key in ("learning_rate", "input_iqr", "target_iqr", "target_outlier_iqr"):
            value = getattr(self, key)
            if key == "learning_rate" and value is None:
                raise ValueError("learning_rate is required")
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{key} must be finite and positive")
        for key in ("weather_encoding", "weather_time_column"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{key} must be a nonempty string")
        for key in ("feature_columns", "model_names"):
            values = getattr(self, key)
            if values is not None and (
                not isinstance(values, list) or not values
                or not all(isinstance(x, str) and x for x in values)
                or len(set(values)) != len(values)
            ):
                raise ValueError(f"{key} must contain unique nonempty strings")
        if not isinstance(self.excluded_dates, dict) or not isinstance(self.row_offsets, dict):
            raise ValueError("excluded_dates and row_offsets must be JSON objects")
        for case, dates in self.excluded_dates.items():
            if not isinstance(case, str) or not isinstance(dates, list):
                raise ValueError("excluded_dates must map case IDs to lists of ISO dates")
            from datetime import date
            for value in dates:
                if not isinstance(value, str):
                    raise ValueError("Excluded dates must be ISO date strings")
                date.fromisoformat(value)
        for case, offset in self.row_offsets.items():
            if not isinstance(case, str) or type(offset) is not int or offset < 0:
                raise ValueError("row_offsets must map case IDs to nonnegative integers")
        if self.window_width > 1 and (self.family != "deep" or (self.protocol == "legacy" and self.cv_mode != "case")):
            raise ValueError("Sliding experiments require case-based deep-learning CV")
        if self.protocol == "temporal":
            if self.samples_per_day * self.sample_period_minutes != 1440:
                raise ValueError("Temporal mode requires samples_per_day * sample_period_minutes == 1440 (a complete day)")
            if self.scaling_scope != "fold" or self.missing != "ffill" or self.window_scope != "case" or self.cv_mode != "temporal":
                raise ValueError("Temporal mode requires cv_mode=temporal, scaling_scope=fold, missing=ffill and window_scope=case; use --protocol legacy for original experiments")
            if self.family == "neighbors":
                raise ValueError("neighbors is a retrieval experiment; use --protocol legacy (no temporal regression score is claimed)")
        elif self.cv_mode == "temporal":
            raise ValueError("cv_mode=temporal requires protocol=temporal")

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible settings."""
        return asdict(self)


def make_config(experiment: str = "dl", overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    """Resolve a notebook preset and explicit overrides.

    Args:
        experiment: Name from EXPERIMENTS.
        overrides: Known dataclass fields to replace after applying the preset.

    Returns:
        Validated experiment configuration.
    """
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment!r}")
    cfg = ExperimentConfig(experiment=experiment)
    if experiment == "baseline":
        cfg.model, cfg.scaler, cfg.missing = "conv1d", "none", "interpolate"
        cfg.cv_mode, cfg.patience = "kfold", 5
        cfg.target_transform, cfg.target_iqr = "identity", 1.5
        cfg.row_offsets = {"CASE_43": 787}
    elif experiment in {"dl", "sliding", "y_log", "sliding_weather", "flow_stacking"}:
        cfg.excluded_dates = {k: list(v) for k, v in KNOWN_EXCLUSIONS.items()}
    if experiment == "sliding":
        cfg.model, cfg.window_width = "textcnn2d", 5
    elif experiment == "y_log":
        cfg.model, cfg.input_iqr = "bilstm", 3.0
    elif experiment == "sliding_weather":
        cfg.window_width, cfg.missing = 5, "ffill"
        cfg.target_transform, cfg.target_iqr, cfg.target_clip = "identity", 1.0, "lower"
    elif experiment == "tutorial":
        cfg.model, cfg.target_transform, cfg.target_iqr = "stacking", "identity", 1.5
        cfg.missing = "interpolate"
    elif experiment == "flow_stacking":
        cfg.model, cfg.target_transform = "stacking", "identity"
        cfg.input_iqr, cfg.target_outlier_iqr, cfg.best_n = 3.0, 5.0, 28
    elif experiment == "neighbors":
        cfg.model, cfg.scaler, cfg.missing = "neighbors", "robust", "ffill"
        cfg.target_transform = "identity"
    values = overrides or {}
    unknown = set(values) - {f.name for f in fields(ExperimentConfig)}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    if "experiment" in values and values["experiment"] != experiment:
        raise ValueError("Conflicting experiment names")
    # Temporal is the v2 default. Only these safe policies change preset values;
    # explicit conflicting overrides are rejected instead of silently ignored.
    protocol = values.get("protocol", "legacy" if experiment == "neighbors" else "temporal")
    if protocol == "temporal":
        cfg.scaling_scope, cfg.missing, cfg.window_scope = "fold", "ffill", "case"
        cfg.cv_mode = "temporal"
        cfg.deterministic = True
    cfg.protocol = protocol
    for key, value in values.items():
        setattr(cfg, key, value)
    cfg.validate()
    return cfg


def read_config(path: str | Path) -> ExperimentConfig:
    """Read a preset override or complete saved JSON configuration."""
    with Path(path).open(encoding="utf-8") as stream:
        values = json.load(stream)
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a JSON object")
    return make_config(values.get("experiment", "dl"), values)
