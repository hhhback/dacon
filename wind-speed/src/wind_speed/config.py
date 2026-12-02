"""Constants and validated options from Final.ipynb."""

from dataclasses import asdict, dataclass
import math
from numbers import Real

TARGET_COLUMN = "풍속 (m/s)"
ID_COLUMN = "ID"
TIME_COLUMN = "측정 시간대"
FEATURE_COLUMNS = (
    "월",
    "일",
    TIME_COLUMN,
    "이슬점 온도(°C)",
    "대기압(mbar)",
    "증기압 부족량(mbar)",
    "공기 밀도 (g/m**3)",
    "풍향 (deg)",
)
MODEL_NAMES = ("bagging", "extra_trees", "random_forest")


@dataclass(frozen=True)
class TrainConfig:
    """Training protocol, split policy, and bounded execution settings."""

    best_n: int = 3
    scaler: str = "standard"
    cv: int = 10
    seed: int = 42
    n_jobs: int = 1
    protocol: str = "safe"
    split: str = "random"
    time_column: str | None = None
    gap_groups: int = 0
    holdout_fraction: float = 0.25
    predict_batch_size: int | None = None

    def validate(self) -> None:
        """Reject invalid settings before training begins."""
        for name in ("best_n", "cv", "seed", "n_jobs", "gap_groups"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be a Python integer, not bool or float.")
        if not 1 <= self.best_n <= len(MODEL_NAMES):
            raise ValueError("best_n must be 1, 2, or 3.")
        if self.cv < 2:
            raise ValueError("cv must be at least 2.")
        if self.scaler not in {"standard", "minmax", "robust"}:
            raise ValueError("scaler must be standard, minmax, or robust.")
        if not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be between 0 and 2**32 - 1.")
        if self.n_jobs == 0:
            raise ValueError("n_jobs cannot be zero.")
        if self.protocol not in {"safe", "notebook"}:
            raise ValueError("protocol must be safe or notebook.")
        if self.split not in {"random", "time"}:
            raise ValueError("split must be random or time.")
        if self.gap_groups < 0:
            raise ValueError("gap_groups must be nonnegative.")
        if (isinstance(self.holdout_fraction, bool)
                or not isinstance(self.holdout_fraction, Real)
                or not math.isfinite(self.holdout_fraction)
                or not 0 < self.holdout_fraction < 1):
            raise ValueError("holdout_fraction must be finite and strictly between 0 and 1.")
        if self.predict_batch_size is not None and (
            type(self.predict_batch_size) is not int or self.predict_batch_size <= 0
        ):
            raise ValueError("predict_batch_size must be a positive integer or None.")
        if self.split == "time":
            if not isinstance(self.time_column, str) or not self.time_column.strip():
                raise ValueError("time split requires an explicit full timestamp time_column.")
            if self.time_column in (*FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN):
                raise ValueError("time_column must be a separate full timestamp column, not a model feature or ID.")
        elif self.time_column is not None or self.gap_groups != 0:
            raise ValueError("time_column and gap_groups are supported only with split=time.")
        if self.protocol == "notebook" and (self.split != "random" or self.holdout_fraction != 0.25):
            raise ValueError("notebook protocol requires random split and holdout_fraction=0.25.")

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible options."""
        return asdict(self)
