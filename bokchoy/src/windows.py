"""Case-local day windows with explicit notebook and channel-stack layouts.

The original notebooks apply ``np.hstack`` to three-dimensional arrays and then
reshape the result. That operation does *not* stack matching minutes across
days. ``layout='notebook'`` deliberately preserves its exact value ordering.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np


def make_windows(
    X: np.ndarray,
    width: int = 1,
    layout: str = "notebook",
    output_2d: bool = False,
) -> np.ndarray:
    """Make one future-looking window for every day of one case.

    Args:
        X: Finite sensor values shaped ``(days, time_steps, features)``. Pass
            only one case at a time unless deliberately reproducing the old
            notebooks' cross-case fold concatenation.
        width: Positive number of days. At least this many days must exist.
        layout: ``notebook`` reproduces the source's hstack, reshape and final
            repeated-block windows exactly. ``channels`` stacks matching
            minutes from consecutive future days and repeats the last day
            when a window extends past the case's end.
        output_2d: Return ``(days, time_steps, features, width)`` if true,
            otherwise ``(days, time_steps, features * width)``. Channel layout
            flattens features before width: index ``feature * width + offset``.
            Notebook layout preserves the source's reshape ordering instead.

    Returns:
        Windows with the same number of samples and dtype as the input.

    Raises:
        ValueError: Inputs, shape, width, layout or values are invalid.

    Notes:
        These windows use future days, as the supplied experiments do. They
        should not be described as causal online prediction. The caller owns
        case boundaries; this function never retrieves or mixes another case.
    """
    values = np.asarray(X)
    if values.ndim != 3 or any(dimension == 0 for dimension in values.shape):
        raise ValueError("X must have nonempty shape (days, time_steps, features).")
    if (
        not np.issubdtype(values.dtype, np.number)
        or np.issubdtype(values.dtype, np.complexfloating)
        or not np.isfinite(values).all()
    ):
        raise ValueError("X must contain only finite real numeric sensor values.")
    if isinstance(width, bool) or not isinstance(width, Integral) or width < 1:
        raise ValueError("width must be a positive integer.")
    width = int(width)
    if layout not in {"notebook", "channels"}:
        raise ValueError("layout must be 'notebook' or 'channels'.")
    if not isinstance(output_2d, bool):
        raise ValueError("output_2d must be a boolean.")
    days, time_steps, features = values.shape
    if days < width:
        raise ValueError(f"Need at least width={width} days; this case has {days}.")
    if width == 1:
        return values[..., None] if output_2d else values

    if layout == "channels":
        indices = np.minimum(
            np.arange(days)[:, None] + np.arange(width)[None, :], days - 1,
        )
        # Advanced indexing gives (days, width, time, features).
        windows = values[indices].transpose(0, 2, 3, 1)
        if output_2d:
            return np.ascontiguousarray(windows)
        return windows.reshape(days, time_steps, features * width)

    windows = np.hstack([
        values[offset: 1 + days + offset - width]
        for offset in range(width)
    ]).reshape(-1, time_steps, features * width)

    # Generalize the literal five-day tails [a,a,b,c,d], [b,b,b,c,d],
    # [c,c,c,c,d], [d,d,d,d,d] without changing how a/b/c/d are extracted.
    blocks = np.split(windows[-1, :, features:], width - 1, axis=1)
    remainder = [
        np.concatenate([blocks[index]] * (index + 1) + blocks[index:], axis=1)
        for index in range(width - 1)
    ]
    windows = np.concatenate([windows, np.stack(remainder, axis=0)], axis=0)
    if output_2d:
        return windows.reshape(days, time_steps, features, width)
    return windows
