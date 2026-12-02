"""Outer held-out evaluation of the entire OOF-stacking training procedure."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from .config import TrainingConfig
from .data import split_training_frame, validate_groups
from .metrics import regression_scores
from .pipeline import TCPipeline
from .utils import available_column_name, dependency_versions


LOGGER = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Out-of-sample predictions plus their complete evaluation settings."""

    predictions: pd.DataFrame
    report: dict[str, Any]


def evaluate_nested_cv(
    frame: pd.DataFrame,
    config: TrainingConfig,
    *,
    outer_cv: int = 5,
) -> EvaluationResult:
    """Evaluate whole fitted stacks on untouched outer validation folds.

    The inner folds create OOF features and fit the meta model. The outer
    validation rows participate in neither feature selection/scaling, base
    fitting, target-based row filtering, nor meta fitting. Every input row is
    scored once, including rows equal to the maximum target.

    Args:
        frame: Full labeled input, including ID and optional group column.
        config: Fold-local training configuration. Legacy mode is rejected.
        outer_cv: Number of external evaluation partitions.

    Returns:
        Predictions in original row order and pooled/fold MAE and NMAE.

    Raises:
        ValueError: Settings or row/group counts cannot support nested CV.
    """
    if config.cv_mode != "fold-local":
        raise ValueError("Nested evaluation requires --cv-mode fold-local; legacy replay cannot be scored here.")
    if not isinstance(outer_cv, Integral) or isinstance(outer_cv, bool) or outer_cv < 2:
        raise ValueError("outer_cv must be an integer of at least 2.")
    _, target = split_training_frame(
        frame, id_column=config.id_column, target_column=config.target_column,
        group_column=config.group_column,
    )
    if len(frame) < outer_cv:
        raise ValueError("outer_cv exceeds the number of input rows.")
    groups = None if config.group_column is None else validate_groups(frame, group_column=config.group_column)
    indices = np.arange(len(frame))
    if groups is None:
        splitter = KFold(n_splits=int(outer_cv), shuffle=True, random_state=config.seed)
        splits = list(splitter.split(indices))
    else:
        if len(pd.unique(groups)) < outer_cv:
            raise ValueError("outer_cv exceeds the number of distinct groups.")
        splitter = GroupKFold(n_splits=int(outer_cv), shuffle=True, random_state=config.seed)
        splits = list(splitter.split(indices, groups=groups))
    for fold, (train_index, _) in enumerate(splits, start=1):
        if len(train_index) < config.cv:
            raise ValueError(f"Outer fold {fold} has fewer training rows than inner cv={config.cv}.")
        if groups is not None and len(pd.unique(groups[train_index])) < config.cv:
            raise ValueError(f"Outer fold {fold} has fewer training groups than inner cv={config.cv}.")
    predictions = np.full(len(frame), np.nan)
    fold_ids = np.zeros(len(frame), dtype=np.int64)
    diagnostics: list[dict[str, Any]] = []
    for fold, (train_index, valid_index) in enumerate(splits, start=1):
        LOGGER.info("Outer evaluation fold %d/%d", fold, outer_cv)
        pipeline = TCPipeline(config).fit(frame.iloc[train_index])
        held_out = frame.iloc[valid_index].drop(columns=[config.target_column])
        predicted = pipeline.predict(held_out)
        predictions[valid_index] = predicted
        fold_ids[valid_index] = fold
        detail = {
            "outer_fold": fold,
            "rows_train": len(train_index),
            "rows_valid": len(valid_index),
            "metrics": regression_scores(target[valid_index], predicted),
            "inner_fold_count": config.cv,
        }
        if groups is not None:
            detail["training_groups"] = len(pd.unique(groups[train_index]))
            detail["validation_groups"] = len(pd.unique(groups[valid_index]))
        diagnostics.append(detail)
        del pipeline
    if not np.isfinite(predictions).all() or not np.all(fold_ids > 0):
        raise RuntimeError("Outer evaluation did not predict every input row exactly once.")
    result = frame.loc[:, [config.id_column, config.target_column]].reset_index(drop=True).copy()
    if config.group_column is not None:
        result[config.group_column] = frame[config.group_column].to_numpy()
    prediction_column = available_column_name("prediction", result.columns)
    result[prediction_column] = predictions
    fold_column = available_column_name("outer_fold", result.columns)
    result[fold_column] = fold_ids
    report = {
        "evaluation_schema_version": 1,
        "evaluation_type": "nested_cv_full_pipeline",
        "config": config.to_dict(),
        "outer_cv": int(outer_cv),
        "inner_cv": config.cv,
        "rows_evaluated": len(frame),
        "prediction_column": prediction_column,
        "fold_column": fold_column,
        "splitter": type(splitter).__name__,
        "metrics": regression_scores(target, predictions),
        "folds": diagnostics,
        "dependencies": dependency_versions(),
        "notes": [
            "Pooled metrics use all held-out predictions, not an unweighted average of fold ratios.",
            "OOF stacking training is repeated independently within each outer training partition.",
            "No validation row is removed by the target-maximum filter.",
            "Repeatedly choosing settings using these scores can still overfit the evaluation.",
            "Use GroupKFold for related entities; chronological validation needs a separate design.",
            "No hyperparameter search is performed by this evaluation function.",
        ],
    }
    return EvaluationResult(result, report)
