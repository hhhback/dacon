"""Original three-model OOF stacking with persistent fold estimators."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import KFold

from .config import TrainConfig
from .preprocessing import FoldPreprocessor
from .splits import SplitPlan

LOGGER = logging.getLogger(__name__)


@dataclass
class FoldResult:
    """OOF features, optional fold-mean evaluation features, and fitted folds."""

    oof: np.ndarray
    evaluation_mean: np.ndarray | None
    models: list[RegressorMixin]


@dataclass
class FoldPredictor:
    """One fitted regressor together with its own fitted input transformations."""

    preprocessor: FoldPreprocessor
    estimator: RegressorMixin

    def predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        """Return finite log-space predictions for a batch of raw rows."""
        values = np.asarray(self.estimator.predict(self.preprocessor.transform(frame)), dtype=float)
        if values.ndim != 1 or len(values) != len(frame) or not np.isfinite(values).all():
            raise ValueError("A fitted fold returned invalid log predictions.")
        return values


@dataclass
class SafeFoldResult:
    """OOF values use NaN where forward CV has no prior training history."""

    oof: np.ndarray
    evaluation_mean: np.ndarray | None
    models: list[FoldPredictor]


def fit_safe_oof(
    model: RegressorMixin,
    frame: pd.DataFrame,
    target: np.ndarray,
    *,
    plan: SplitPlan,
    config: TrainConfig,
    evaluation: pd.DataFrame | None = None,
    retain_models: bool = True,
) -> SafeFoldResult:
    """Fit each preprocessor on training rows only and stream holdout means."""
    oof = np.full((len(frame), 1), np.nan)
    evaluation_sum = None if evaluation is None else np.zeros(len(evaluation), dtype=float)
    saved = []
    for number, (train_index, validation_index) in enumerate(plan.folds):
        LOGGER.info("%s fold %d/%d", type(model).__name__, number + 1, len(plan.folds))
        preprocessor = FoldPreprocessor.fit(frame.iloc[train_index], config.scaler)
        estimator = clone(model)
        estimator.fit(preprocessor.transform(frame.iloc[train_index]), target[train_index])
        predictor = FoldPredictor(preprocessor, estimator)
        oof[validation_index, 0] = predictor.predict_log(frame.iloc[validation_index])
        if evaluation_sum is not None:
            batch = config.predict_batch_size or len(evaluation)
            for start in range(0, len(evaluation), batch):
                evaluation_sum[start:start + batch] += predictor.predict_log(evaluation.iloc[start:start + batch])
        if retain_models:
            saved.append(predictor)
    evaluation_mean = None if evaluation_sum is None else (evaluation_sum / len(plan.folds)).reshape(-1, 1)
    if not np.isfinite(oof[plan.oof_mask]).all():
        raise ValueError("OOF predictions are missing on rows designated for meta-model fitting.")
    return SafeFoldResult(oof, evaluation_mean, saved)


def make_base_models(config: TrainConfig) -> dict[str, RegressorMixin]:
    """Create estimators in notebook order, retaining library defaults."""
    config.validate()
    options = {"n_jobs": config.n_jobs, "random_state": config.seed}
    return {
        "bagging": BaggingRegressor(**options),
        "extra_trees": ExtraTreesRegressor(**options),
        "random_forest": RandomForestRegressor(**options),
    }


def fit_oof(
    model: RegressorMixin,
    features: np.ndarray,
    target: np.ndarray,
    *,
    n_folds: int,
    seed: int,
    evaluation: np.ndarray | None = None,
) -> FoldResult:
    """Fit shuffled KFold estimators and reproduce the notebook's OOF output.

    Args:
        model: Unfitted base regressor with its original parameters.
        features: Already scaled training features.
        target: Log-transformed training targets.
        n_folds: Number of shuffled folds.
        seed: KFold random state.
        evaluation: Optional already scaled holdout features.

    Returns:
        OOF column, optional mean prediction column, and every fitted fold.

    Raises:
        ValueError: The number of folds is invalid for the training rows.
    """
    if features.ndim != 2 or target.ndim != 1 or len(features) != len(target):
        raise ValueError("features must be 2D and target must be a matching 1D array.")
    if not 2 <= n_folds <= len(features):
        raise ValueError(f"cv={n_folds} requires at least {n_folds} training rows; got {len(features)}.")
    folds = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.zeros((len(features), 1))
    predictions = np.zeros(len(evaluation)) if evaluation is not None else None
    fitted_models: list[RegressorMixin] = []
    for fold_index, (train_index, valid_index) in enumerate(folds.split(features, target)):
        LOGGER.info("%s fold %d/%d", type(model).__name__, fold_index + 1, n_folds)
        # Each original estimator has warm_start=False and a fixed random_state.
        # A clone therefore preserves fit behavior and retains every fitted fold.
        fitted = clone(model)
        fitted.fit(features[train_index], target[train_index])
        oof[valid_index, :] = fitted.predict(features[valid_index]).reshape(-1, 1)
        if predictions is not None:
            predictions += fitted.predict(evaluation)
        fitted_models.append(fitted)
    mean = None if predictions is None else (predictions / n_folds).reshape(-1, 1)
    return FoldResult(oof=oof, evaluation_mean=mean, models=fitted_models)


def mean_fold_prediction(models: list[RegressorMixin], features: np.ndarray) -> np.ndarray:
    """Average fitted fold predictions in the same order as the notebook."""
    if not models:
        raise ValueError("No fitted fold models were found.")
    predictions = np.zeros(len(features), dtype=float)
    for model in models:
        predictions += model.predict(features)
    return (predictions / len(models)).reshape(-1, 1)
