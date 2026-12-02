"""Validated configuration and the two original notebook presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral
from typing import Any


@dataclass(frozen=True)
class TrainingConfig:
    """Parameters that influence preprocessing or model training.

    Args:
        variant: Source notebook preset.
        seed: Model and fold seed; None chooses 42 for FE or 811 for baseline.
        cv: Number of shuffled KFold splits.
        scaler: Original option; even ``robust`` maps to MinMaxScaler.
        n_jobs: Estimator worker count. -1 uses available CPUs.
        selection_iterations: LightGBM fits for the FE preset.
        selection_sample_size: Columns sampled on each FE iteration.
        selection_top_k: Maximum number of selected FE columns.
        selection_seed: First feature-sampling seed, originally always 42.
        id_column: Identifier column excluded from modeling.
        target_column: Regression target excluded from modeling.
        cv_mode: fold-local fits preprocessing within each fold; legacy replays
            the original global preprocessing and must not be used for scoring.
        filter_max_target: Retain the baseline's maximum-target filter. In the
            default mode it is applied only to each fold's training rows.
        group_column: Optional entity/composition ID for disjoint group folds.
    """

    variant: str = "feature-engineering"
    seed: int | None = None
    cv: int = 10
    scaler: str = "standard"
    n_jobs: int = 1
    selection_iterations: int = 1000
    selection_sample_size: int = 20
    selection_top_k: int = 100
    selection_seed: int = 42
    id_column: str = "ID"
    target_column: str = "critical_temp"
    cv_mode: str = "fold-local"
    filter_max_target: bool = True
    group_column: str | None = None

    def __post_init__(self) -> None:
        """Resolve notebook defaults and reject ambiguous settings."""
        if not isinstance(self.variant, str) or self.variant not in {"feature-engineering", "baseline"}:
            raise ValueError("variant must be 'feature-engineering' or 'baseline'.")
        if self.seed is None:
            object.__setattr__(self, "seed", 42 if self.variant == "feature-engineering" else 811)
        if not isinstance(self.scaler, str) or self.scaler not in {"standard", "minmax", "robust"}:
            raise ValueError("scaler must be standard, minmax, or robust.")
        if not isinstance(self.cv_mode, str) or self.cv_mode not in {"fold-local", "legacy"}:
            raise ValueError("cv_mode must be fold-local or legacy.")
        if not isinstance(self.cv, Integral) or isinstance(self.cv, bool) or self.cv < 2:
            raise ValueError("cv must be an integer of at least 2.")
        for name in ("selection_iterations", "selection_sample_size", "selection_top_k"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ("seed", "selection_seed"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or not 0 <= value < 2**32:
                raise ValueError(f"{name} must be an integer between 0 and 2**32 - 1.")
        if self.selection_seed + self.selection_iterations - 1 >= 2**32:
            raise ValueError("Feature-selection seed sequence exceeds NumPy's seed range.")
        if not isinstance(self.n_jobs, Integral) or isinstance(self.n_jobs, bool) or self.n_jobs == 0:
            raise ValueError("n_jobs must be a nonzero integer.")
        columns = [self.id_column, self.target_column]
        if self.group_column is not None:
            columns.append(self.group_column)
        if any(not isinstance(name, str) or not name.strip() for name in columns):
            raise ValueError("ID, target and group columns must have nonempty string names.")
        if len(set(columns)) != len(columns):
            raise ValueError("ID, target and group column names must be distinct.")
        if self.cv_mode == "legacy" and self.group_column is not None:
            raise ValueError("Group-aware CV requires --cv-mode fold-local.")
        if not isinstance(self.filter_max_target, bool):
            raise ValueError("filter_max_target must be a bool.")
        for name in ("cv", "seed", "selection_seed", "n_jobs", "selection_iterations", "selection_sample_size", "selection_top_k"):
            object.__setattr__(self, name, int(getattr(self, name)))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible snapshot of the effective configuration."""
        return asdict(self)
