"""The notebooks' three-model OOF stacking, with all fold models retained."""

from __future__ import annotations

import logging
from numbers import Integral
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

LOGGER = logging.getLogger(__name__)


def make_base_estimators(
    variant: str, seed: int, n_jobs: int = -1
) -> list[tuple[str, BaseEstimator]]:
    """Create the estimators that are actually used by each notebook.

    Args:
        variant: ``feature-engineering`` or ``baseline``.
        seed: Random state used by every tree ensemble and the fold splitter.
        n_jobs: Number of workers within one ensemble; ``-1`` uses all cores.

    Returns:
        Named estimators in the original bagging, ExtraTrees, random forest order.

    Raises:
        ValueError: If the variant or worker count is unsupported.
    """
    if variant not in {"feature-engineering", "baseline"}:
        raise ValueError(f"Unsupported variant: {variant!r}.")
    if not isinstance(n_jobs, Integral) or isinstance(n_jobs, bool) or n_jobs == 0:
        raise ValueError("n_jobs must be a nonzero integer.")
    extra_trees_count = 200 if variant == "feature-engineering" else 500
    return [
        (
            "bagging",
            BaggingRegressor(n_estimators=20, n_jobs=n_jobs, random_state=seed),
        ),
        (
            "extra_trees",
            ExtraTreesRegressor(
                n_estimators=extra_trees_count, n_jobs=n_jobs, random_state=seed
            ),
        ),
        (
            "random_forest",
            RandomForestRegressor(n_estimators=200, n_jobs=n_jobs, random_state=seed),
        ),
    ]


def _numeric_matrix(values: Any, name: str) -> np.ndarray:
    """Validate a finite, nonempty two-dimensional numeric matrix."""
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must contain real numeric values.")
    try:
        matrix = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc
    if matrix.ndim != 2 or min(matrix.shape) == 0:
        raise ValueError(f"{name} must be a nonempty 2D array.")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return matrix


def _prediction_vector(estimator: Any, matrix: np.ndarray) -> np.ndarray:
    """Validate a regressor's one-dimensional prediction."""
    values = np.asarray(estimator.predict(matrix), dtype=np.float64)
    if values.shape != (len(matrix),) or not np.isfinite(values).all():
        raise ValueError("A base estimator returned invalid regression predictions.")
    return values


class StackingEnsemble(RegressorMixin, BaseEstimator):
    """Fit the notebooks' OOF features and unregularized linear meta-regressor.

    Each base learner trains on each shuffled KFold training partition. Its
    held-out predictions populate one OOF column. At inference, predictions
    from all stored folds are averaged, then passed to ``LinearRegression``.
    No learner is refitted on all rows after CV: doing so would change the
    notebooks' prediction algorithm.

    Args:
        estimators: Named, unfitted sklearn-compatible regressors.
        n_splits: Number of shuffled KFold partitions.
        seed: Random state for KFold.
    """

    def __init__(
        self,
        estimators: list[tuple[str, BaseEstimator]],
        n_splits: int = 10,
        seed: int = 42,
    ) -> None:
        self.estimators = estimators
        self.n_splits = n_splits
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "StackingEnsemble":
        """Train every fold model and the OOF linear meta-regressor.

        Args:
            X: Preprocessed training matrix, with shape ``(rows, features)``.
            y: One target per training row, with shape ``(rows,)``.

        Returns:
            This fitted instance.

        Raises:
            ValueError: If the data, fold count, or estimator names are invalid.
        """
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        matrix = _numeric_matrix(X, "X")
        if np.iscomplexobj(y):
            raise ValueError("y must contain real numeric values.")
        try:
            target = np.asarray(y, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("y must contain numeric values.") from exc
        if target.shape != (len(matrix),) or not np.isfinite(target).all():
            raise ValueError("y must be a finite 1D array with one value per X row.")
        if (
            not isinstance(self.n_splits, Integral)
            or isinstance(self.n_splits, bool)
            or not 2 <= self.n_splits <= len(matrix)
        ):
            raise ValueError("n_splits must be an integer from 2 through the row count.")
        if not self.estimators:
            raise ValueError("At least one base estimator is required.")
        names = [name for name, _ in self.estimators]
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("Estimator names must be nonempty strings.")
        if len(set(names)) != len(names):
            raise ValueError("Estimator names must be unique.")

        oof = np.zeros((len(matrix), len(self.estimators)), dtype=np.float64)
        all_fold_models: list[list[BaseEstimator]] = []
        for column, (name, prototype) in enumerate(self.estimators):
            folds = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
            learner_folds: list[BaseEstimator] = []
            for fold, (train_indices, valid_indices) in enumerate(folds.split(matrix, target)):
                LOGGER.info("Training %s: fold %d/%d", name, fold + 1, self.n_splits)
                model = clone(prototype)
                model.fit(matrix[train_indices], target[train_indices])
                oof[valid_indices, column] = _prediction_vector(model, matrix[valid_indices])
                learner_folds.append(model)
            all_fold_models.append(learner_folds)

        meta_model = LinearRegression()
        meta_model.fit(oof, target)
        self.estimator_names_ = names
        self.fold_models_ = all_fold_models
        self.oof_predictions_ = oof
        self.meta_model_ = meta_model
        self.n_features_in_ = matrix.shape[1]
        self.n_samples_seen_ = matrix.shape[0]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return one mean fold-prediction column per base estimator.

        Args:
            X: Matrix in the same feature order and preprocessing as training.

        Returns:
            Meta-regressor features with shape ``(rows, base_estimators)``.

        Raises:
            NotFittedError: If training has not completed.
            ValueError: If the data has the wrong shape or contains invalid values.
        """
        if not hasattr(self, "meta_model_"):
            raise NotFittedError("StackingEnsemble must be fitted before inference.")
        matrix = _numeric_matrix(X, "X")
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, received {matrix.shape[1]}."
            )
        result = np.zeros((len(matrix), len(self.fold_models_)), dtype=np.float64)
        for column, fold_models in enumerate(self.fold_models_):
            # Keep the same axis and reduction order as the notebooks.
            fold_predictions = np.zeros((len(matrix), len(fold_models)), dtype=np.float64)
            for fold, model in enumerate(fold_models):
                fold_predictions[:, fold] = _prediction_vector(model, matrix)
            result[:, column] = np.mean(fold_predictions, axis=1)
        return result

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values without clipping, rounding, or retraining.

        Args:
            X: Matrix in the same feature order and preprocessing as training.

        Returns:
            A one-dimensional array of target predictions.
        """
        meta_features = self.transform(X)
        predictions = np.asarray(self.meta_model_.predict(meta_features), dtype=np.float64)
        if not np.isfinite(predictions).all():
            raise ValueError("The meta-regressor returned non-finite predictions.")
        return predictions
