"""Repeated random-subset LightGBM gain selection from Feature_Engineering."""

from __future__ import annotations

import logging
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

LOGGER = logging.getLogger(__name__)


def _make_gain_model(model_seed: int, n_jobs: int, *, deterministic: bool = False) -> Any:
    """Import LightGBM only when its feature-selection algorithm is needed."""
    try:
        from lightgbm import LGBMRegressor
    except ImportError as exc:
        raise ImportError(
            "The feature-engineering variant requires LightGBM. "
            "Install the project's requirements.txt before training it."
        ) from exc
    parameters = {"n_jobs": n_jobs, "random_state": model_seed}
    if deterministic:
        parameters.update({"deterministic": True, "force_col_wise": True})
    return LGBMRegressor(**parameters)


def _validate_frame(frame: pd.DataFrame) -> None:
    """Validate a numeric feature table without modifying its values."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Feature selection requires a nonempty pandas DataFrame.")
    if not frame.columns.is_unique or any(not isinstance(c, str) or not c.strip() for c in frame.columns):
        raise ValueError("Feature names must be unique nonempty strings.")
    if any(
        not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_complex_dtype(dtype)
        for dtype in frame.dtypes
    ):
        raise ValueError("All feature-selection columns must be real numeric values.")
    try:
        with np.errstate(over="raise", invalid="raise"):
            values = frame.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError, OverflowError, FloatingPointError) as exc:
        raise ValueError("Feature-selection values must be numeric and finite.") from exc
    if not np.isfinite(values).all():
        raise ValueError("Feature-selection data contains NaN or infinite values.")


class GainFeatureSelector:
    """Rank features by mean LightGBM gain across sampled appearances.

    A feature absent from an iteration does not receive a zero gain. The
    implementation keeps the source's pandas groupby and sorting semantics,
    including their ordering for tied importances. Sampling always starts at
    42 by default, independently of the regressor's random state.

    Args:
        n_iterations: Number of random-subset model fits; originally 1000.
        sample_size: Columns sampled without replacement per fit; originally 20.
        top_k: Maximum number of features retained; originally 100.
        sampling_seed: First random subset seed; incremented once per iteration.
        model_seed: LightGBM random state, unchanged between iterations.
        n_jobs: LightGBM workers; ``-1`` uses all cores.
        deterministic: Enable LightGBM deterministic CPU training with its
            column-wise builder; defaults to the original model parameters.
        stable_ranking: Resolve equal mean gain in lexicographic feature-name
            order through stable sorting; False preserves the notebook sort.
    """

    def __init__(
        self,
        n_iterations: int = 1000,
        sample_size: int = 20,
        top_k: int = 100,
        sampling_seed: int = 42,
        model_seed: int = 42,
        n_jobs: int = -1,
        deterministic: bool = False,
        stable_ranking: bool = False,
    ) -> None:
        self.n_iterations = n_iterations
        self.sample_size = sample_size
        self.top_k = top_k
        self.sampling_seed = sampling_seed
        self.model_seed = model_seed
        self.n_jobs = n_jobs
        self.deterministic = deterministic
        self.stable_ranking = stable_ranking

    def fit(self, frame: pd.DataFrame, y: np.ndarray) -> "GainFeatureSelector":
        """Run the original repeated-subset gain ranking.

        Args:
            frame: Full engineered training features, already scaled once.
            y: One numeric target per row, in the same positional order.

        Returns:
            This fitted instance. ``importance_`` contains all sampled features
            in descending gain order; ``selected_features_`` contains the top K.

        Raises:
            ValueError: If parameters, data, or model importances are invalid.
            ImportError: If LightGBM is not installed.
        """
        for attribute in ("input_features_", "selected_features_", "importance_"):
            self.__dict__.pop(attribute, None)
        _validate_frame(frame)
        for name in ("n_iterations", "sample_size", "top_k"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.sample_size > frame.shape[1]:
            raise ValueError(
                f"sample_size={self.sample_size} exceeds the {frame.shape[1]} available "
                "features; the original algorithm samples without replacement."
            )
        for name in ("sampling_seed", "model_seed"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or not 0 <= int(value) <= 2**32 - 1:
                raise ValueError(f"{name} must be an integer in [0, 2**32 - 1].")
        if int(self.sampling_seed) + int(self.n_iterations) - 1 > 2**32 - 1:
            raise ValueError("All sampling seeds must be integers in [0, 2**32 - 1].")
        if not isinstance(self.deterministic, bool) or not isinstance(self.stable_ranking, bool):
            raise ValueError("deterministic and stable_ranking must be booleans.")
        if not isinstance(self.n_jobs, Integral) or isinstance(self.n_jobs, bool) or self.n_jobs == 0:
            raise ValueError("n_jobs must be a nonzero integer.")
        try:
            raw_target = np.asarray(y)
            if raw_target.dtype.kind not in "iuf":
                raise ValueError("Target dtype must be real numeric.")
            with np.errstate(over="raise", invalid="raise"):
                target = raw_target.astype(np.float64)
        except (TypeError, ValueError, OverflowError, FloatingPointError) as exc:
            raise ValueError("Feature-selection targets must be finite real numeric values.") from exc
        if target.shape != (len(frame),) or not np.isfinite(target).all():
            raise ValueError("Targets must be a finite 1D array with one value per row.")

        records: list[tuple[float, str]] = []
        for iteration in range(self.n_iterations):
            # RandomState reproduces np.random.seed(seed); DataFrame.sample(...)
            # without changing the process-wide RNG or coupling model RNG to it.
            sampled = frame.sample(
                n=self.sample_size,
                axis=1,
                random_state=np.random.RandomState(self.sampling_seed + iteration),
            )
            if self.deterministic:
                model = _make_gain_model(self.model_seed, self.n_jobs, deterministic=True)
            else:
                # Keep this two-argument call for original factory compatibility.
                model = _make_gain_model(self.model_seed, self.n_jobs)
            model.fit(sampled, target)
            try:
                raw_gains = np.asarray(model.booster_.feature_importance("gain"))
                if raw_gains.dtype.kind not in "iuf":
                    raise ValueError("Gain dtype must be real numeric.")
                with np.errstate(over="raise", invalid="raise"):
                    gains = raw_gains.astype(np.float64)
            except (TypeError, ValueError, OverflowError, FloatingPointError) as exc:
                raise ValueError("LightGBM returned invalid real feature gains.") from exc
            if gains.shape != (self.sample_size,) or not np.isfinite(gains).all() or (gains < 0).any():
                raise ValueError("LightGBM returned invalid feature gains.")
            records.extend(sorted(zip(gains.tolist(), sampled.columns.tolist())))
            if iteration == 0 or (iteration + 1) % 100 == 0 or iteration + 1 == self.n_iterations:
                LOGGER.info("Feature selection: %d/%d", iteration + 1, self.n_iterations)

        feature_imp = pd.DataFrame(records, columns=["Value", "Feature"])
        means = feature_imp.groupby("Feature", sort=True)["Value"].mean()
        if not np.isfinite(means.to_numpy(dtype=np.float64)).all():
            raise ValueError("Mean feature gain overflowed; cannot produce a finite ranking.")
        if self.stable_ranking:
            ranked = means.sort_values(ascending=False, kind="mergesort")
        else:
            ranked = means.sort_values(ascending=False)
        self.input_features_ = frame.columns.tolist()
        self.selected_features_ = ranked.iloc[: self.top_k].index.tolist()
        self.importance_ = ranked.rename("Value").rename_axis("Feature").reset_index()
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Select fitted features in their saved ranking order.

        Args:
            frame: A table with the same full feature set seen during fitting.

        Returns:
            A copy containing only the selected columns in training order.

        Raises:
            NotFittedError: If no ranking has been fitted.
            ValueError: If input features are missing or unexpected.
        """
        if not hasattr(self, "selected_features_"):
            raise NotFittedError("GainFeatureSelector must be fitted before transform.")
        _validate_frame(frame)
        missing = sorted(set(self.input_features_) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(self.input_features_))
        if missing or extra:
            raise ValueError(f"Feature schema mismatch: missing={missing}, unexpected={extra}.")
        return frame.loc[:, self.selected_features_].copy()
