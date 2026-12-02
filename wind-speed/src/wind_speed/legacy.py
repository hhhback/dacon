"""Two-phase holdout evaluation and final training from Final.ipynb."""

import logging
import os
import random

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from .artifacts import StackingArtifact, runtime_versions
from .config import FEATURE_COLUMNS, TrainConfig
from .models import FoldPredictor, fit_oof, make_base_models
from .preprocessing import (
    encode_features,
    fit_time_encoder,
    inverse_target,
    log_target,
    make_scaler,
    FoldPreprocessor,
    validate_ids,
)

LOGGER = logging.getLogger(__name__)


def set_seeds(seed: int) -> None:
    """Set notebook RNG seeds; PYTHONHASHSEED affects newly started processes."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def train_notebook(
    train: pd.DataFrame, config: TrainConfig
) -> tuple[StackingArtifact, dict[str, object]]:
    """Evaluate all three base models, then train the selected final stack.

    Args:
        train: Original train.csv frame, including ID and raw positive targets.
        config: Notebook-compatible settings.

    Returns:
        Complete inference artifact and JSON-compatible evaluation metadata.

    Notes:
        The encoder is fitted before the holdout split. Scaling is fitted before
        the inner KFold. Base ranking uses each last fitted fold, not the fold
        average. The holdout stack always uses all three models. These choices
        intentionally preserve the supplied notebook and are documented risks.
    """
    config.validate()
    validate_ids(train)
    set_seeds(config.seed)
    target = log_target(train)
    encoder = fit_time_encoder(train)
    features = encode_features(train, encoder)
    train_features, holdout_features, train_target, holdout_target = train_test_split(
        features, target, random_state=config.seed
    )
    if len(train_features) < config.cv:
        raise ValueError(
            f"cv={config.cv} exceeds the {len(train_features)} rows remaining after "
            "the original 75%/25% holdout split. Reduce cv or provide more data."
        )
    # This placement is deliberately source-faithful, including inner-fold leakage.
    scaler = make_scaler(config.scaler, protocol="notebook")
    scaled_train = scaler.fit_transform(train_features)
    scaled_holdout = scaler.transform(holdout_features)
    base_models = make_base_models(config)
    oof_columns: list[np.ndarray] = []
    holdout_columns: list[np.ndarray] = []
    base_scores: dict[str, float] = {}
    for name, base in base_models.items():
        LOGGER.info("Holdout phase: %s", name)
        result = fit_oof(
            base,
            scaled_train,
            train_target,
            n_folds=config.cv,
            seed=config.seed,
            evaluation=scaled_holdout,
        )
        oof_columns.append(result.oof)
        holdout_columns.append(result.evaluation_mean)
        # Notebook Cell 18 uses the estimator left fitted on the LAST fold.
        last_fold_prediction = result.models[-1].predict(scaled_holdout)
        base_scores[name] = float(
            mean_absolute_error(inverse_target(holdout_target), inverse_target(last_fold_prediction))
        )
        del result
    ranking = sorted(base_scores, key=base_scores.get)
    top_names = set(ranking[: config.best_n])
    selected_names = [name for name in base_models if name in top_names]

    # Notebook Cell 21 always evaluates all three columns, even when best_n < 3.
    validation_meta = LinearRegression().fit(np.hstack(oof_columns), train_target)
    validation_prediction = validation_meta.predict(np.hstack(holdout_columns))
    validation_mae = float(
        mean_absolute_error(inverse_target(holdout_target), inverse_target(validation_prediction))
    )
    metrics: dict[str, object] = {
        "config": config.to_dict(),
        "n_rows": len(train),
        "holdout_train_rows": len(train_features),
        "holdout_validation_rows": len(holdout_features),
        "feature_columns": list(FEATURE_COLUMNS),
        "effective_scaler": type(scaler).__name__,
        "base_last_fold_mae": base_scores,
        "base_rank_order": ranking,
        "validation_all_models_mae": validation_mae,
        "validation_model_names": list(base_models),
        "selected_model_names": selected_names,
        "base_selection_method": "last_inner_fold_holdout_exp_round2_mae",
        "scaling_scope": "outer_training_before_inner_cv; full_training_before_final_cv",
        "split_audit": {"strategy": "random", "chronology_claim": False},
        "validation_caveat": "Notebook compatibility: holdout selects base models; mae_all evaluates all three models.",
        "versions": runtime_versions(),
        "base_estimator_parameters": {
            name: base.get_params(deep=False) for name, base in base_models.items()
        },
    }

    # Refit the same scaler on all training rows, matching Notebook Cell 23.
    final_features = scaler.fit_transform(features)
    shared_preprocessor = FoldPreprocessor(encoder, scaler, protocol="notebook", fit_row_count=len(train))
    final_models = {}
    final_oof: list[np.ndarray] = []
    for name in selected_names:
        LOGGER.info("Final phase: %s", name)
        result = fit_oof(
            base_models[name], final_features, target, n_folds=config.cv, seed=config.seed
        )
        final_models[name] = [FoldPredictor(shared_preprocessor, estimator) for estimator in result.models]
        final_oof.append(result.oof)
    final_meta = LinearRegression().fit(np.hstack(final_oof), target)
    artifact = StackingArtifact(
        base_models=final_models,
        meta_model=final_meta,
        metadata=metrics,
    )
    artifact.validate()
    return artifact, metrics
