"""Fitted growth-rate clipping and target-domain transforms."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import numpy as np


class TargetTransform:
    """Apply fitted IQR clipping followed by identity or log1p transformation.

    Use ``clip='lower', iqr_weight=1`` for the training target operation in the
    weather/sliding-v0 notebook. Clipping is intentionally not inverted; it is
    a training-label operation. ``inverse`` only reverses the target domain.

    Args:
        kind: ``identity`` or ``log1p``.
        iqr_weight: Nonnegative multiplier of the fitted interquartile range.
            ``None`` disables target clipping.
        clip: Which fitted bound to apply: ``both``, ``lower`` or ``upper``.

    Raises:
        ValueError: Configuration is invalid.
    """

    def __init__(
        self,
        kind: str = "identity",
        iqr_weight: float | None = None,
        clip: str = "both",
    ) -> None:
        if kind not in {"identity", "log1p"}:
            raise ValueError("kind must be 'identity' or 'log1p'.")
        if clip not in {"both", "lower", "upper"}:
            raise ValueError("clip must be 'both', 'lower' or 'upper'.")
        if iqr_weight is not None and (
            isinstance(iqr_weight, bool)
            or not isinstance(iqr_weight, Real)
            or not math.isfinite(float(iqr_weight))
            or iqr_weight < 0
        ):
            raise ValueError("iqr_weight must be finite and nonnegative, or None.")
        self.kind = kind
        self.iqr_weight = None if iqr_weight is None else float(iqr_weight)
        self.clip = clip
        self.lower_bound_: float | None = None
        self.upper_bound_: float | None = None
        self.fitted_ = False

    @staticmethod
    def _array(values: np.ndarray, name: str) -> np.ndarray:
        """Validate a vector or one-column array and retain its shape."""
        raw = np.asarray(values)
        if not (raw.ndim == 1 or (raw.ndim == 2 and raw.shape[1] == 1)) or raw.size == 0:
            raise ValueError(f"{name} must have nonempty shape (n,) or (n, 1).")
        if not np.issubdtype(raw.dtype, np.number) or np.issubdtype(raw.dtype, np.complexfloating):
            raise ValueError(f"{name} must contain finite real numbers.")
        array = raw.astype(np.float64, copy=False)
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must contain finite real numbers.")
        return array

    def _check_fitted(self) -> None:
        """Require explicit fitting even for an unclipped identity transform."""
        if not self.fitted_:
            raise RuntimeError("TargetTransform is not fitted; call fit(y) first.")

    def _check_domain(self, values: np.ndarray) -> None:
        """Check the growth-rate domain needed by log1p."""
        if self.kind == "log1p" and np.any(values <= -1):
            raise ValueError("log1p targets must all be greater than -1.")

    def fit(self, y: np.ndarray) -> TargetTransform:
        """Learn IQR bounds from the supplied training labels only.

        Args:
            y: Finite training labels shaped ``(n,)`` or ``(n, 1)``.

        Returns:
            This fitted transform.

        Raises:
            ValueError: Labels are invalid or fitted bounds overflow.
        """
        values = self._array(y, "y")
        self._check_domain(values)
        lower = upper = None
        if self.iqr_weight is not None:
            try:
                with np.errstate(over="raise", invalid="raise"):
                    q25, q75 = np.quantile(values, [0.25, 0.75])
                    spread = (q75 - q25) * self.iqr_weight
                    lower, upper = float(q25 - spread), float(q75 + spread)
            except FloatingPointError as exc:
                raise ValueError("IQR target bounds overflowed; inspect the target scale.") from exc
            if not math.isfinite(lower) or not math.isfinite(upper):
                raise ValueError("IQR target bounds must be finite.")
        self.lower_bound_ = lower
        self.upper_bound_ = upper
        self.fitted_ = True
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        """Clip using learned bounds and transform to the model's target domain.

        Args:
            y: Growth-rate labels shaped ``(n,)`` or ``(n, 1)``.

        Returns:
            A float64 array with the same shape as ``y``.

        Raises:
            RuntimeError: ``fit`` has not been called.
            ValueError: Values violate the input or log1p domain.
        """
        self._check_fitted()
        values = self._array(y, "y").copy()
        self._check_domain(values)
        if self.iqr_weight is not None:
            if self.clip in {"both", "lower"}:
                values = np.maximum(values, self.lower_bound_)
            if self.clip in {"both", "upper"}:
                values = np.minimum(values, self.upper_bound_)
        if self.kind == "log1p":
            self._check_domain(values)
            return np.log1p(values)
        return values

    def inverse(self, predictions: np.ndarray) -> np.ndarray:
        """Return predictions to growth-rate units without arbitrary clipping.

        Args:
            predictions: Model outputs shaped ``(n,)`` or ``(n, 1)``.

        Returns:
            Identity or ``expm1`` predictions, preserving the input shape.

        Raises:
            RuntimeError: ``fit`` has not been called.
            ValueError: Values are invalid or exponentiation overflows.
        """
        self._check_fitted()
        values = self._array(predictions, "predictions")
        if self.kind == "identity":
            return values.copy()
        try:
            with np.errstate(over="raise", invalid="raise"):
                result = np.expm1(values)
        except FloatingPointError as exc:
            raise ValueError("expm1 predictions overflowed; inspect model output values.") from exc
        if not np.isfinite(result).all():
            raise ValueError("Inverse-transformed predictions are not finite.")
        return result

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible configuration and learned bounds."""
        return {
            "kind": self.kind,
            "iqr_weight": self.iqr_weight,
            "clip": self.clip,
            "fitted": self.fitted_,
            "lower_bound": self.lower_bound_,
            "upper_bound": self.upper_bound_,
        }
