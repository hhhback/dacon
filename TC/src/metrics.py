"""The notebook's normalized mean absolute error."""

from __future__ import annotations

import numpy as np


def nmae(true: np.ndarray, pred: np.ndarray) -> float:
    """Compute mean(abs(true - pred)) / mean(abs(true)).

    Args:
        true: One-dimensional finite target values.
        pred: One-dimensional finite predictions of the same length.

    Returns:
        Normalized mean absolute error.

    Raises:
        ValueError: Inputs have invalid shapes/values or a zero denominator.
    """
    score = regression_scores(true, pred)["nmae"]
    if score is None:
        raise ValueError("NMAE is undefined when all target values are zero.")
    return score


def regression_scores(true: np.ndarray, pred: np.ndarray) -> dict[str, float | None]:
    """Compute finite MAE and NMAE with scaling to avoid avoidable overflow.

    Args:
        true: One-dimensional real target values.
        pred: One-dimensional real predictions in the same order.

    Returns:
        MAE and NMAE. NMAE is None for an all-zero target.

    Raises:
        ValueError: Shape/type/value is invalid or the result exceeds float64.
    """
    if np.iscomplexobj(true) or np.iscomplexobj(pred):
        raise ValueError("Metric inputs must be real, not complex.")
    try:
        true = np.asarray(true, dtype=np.float64)
        pred = np.asarray(pred, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Metric inputs must be real numeric values representable as float64.") from exc
    if true.ndim != 1 or pred.shape != true.shape or true.size == 0:
        raise ValueError("NMAE requires nonempty one-dimensional arrays with equal shapes.")
    if not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("NMAE inputs must be finite.")
    # Preserve the original arithmetic for ordinary data. Normalize only when
    # direct subtraction/reduction would overflow or erase a tiny denominator.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        direct_mae = float(np.mean(np.abs(true - pred)))
        direct_denominator = float(np.mean(np.abs(true)))
        if np.isfinite(direct_mae) and np.isfinite(direct_denominator):
            if direct_denominator > 0:
                direct_score = direct_mae / direct_denominator
                if np.isfinite(direct_score):
                    return {"mae": direct_mae, "nmae": float(direct_score)}
            elif not np.any(true != 0):
                return {"mae": direct_mae, "nmae": None}
        if np.isfinite(direct_mae) and not np.isfinite(direct_denominator):
            # The target reduction may overflow even when the residuals are
            # precise and small. Preserve those residuals instead of subtracting
            # two rescaled near-equal numbers and losing significant digits.
            target_scale = float(np.max(np.abs(true)))
            stable_denominator = float(np.mean(np.abs(true / target_scale)) * target_scale)
            return {"mae": direct_mae, "nmae": float(direct_mae / stable_denominator)}
    scale = max(float(np.max(np.abs(true))), float(np.max(np.abs(pred))))
    if scale == 0:
        return {"mae": 0.0, "nmae": None}
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        normalized_error = float(np.mean(np.abs(true / scale - pred / scale)))
        mae = float(normalized_error * scale)
        normalized_target = float(np.mean(np.abs(true / scale)))
        if not np.any(true != 0):
            score = None
        elif normalized_target == 0:
            raise ValueError("NMAE exceeds float64 range for these target/prediction magnitudes.")
        else:
            score = float(normalized_error / normalized_target)
    if not np.isfinite(mae) or (score is not None and not np.isfinite(score)):
        raise ValueError("Regression metric exceeds float64 range.")
    return {"mae": mae, "nmae": score}
