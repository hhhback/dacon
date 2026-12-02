"""Development-only model selection and untouched holdout evaluation."""

import hashlib
import logging
import random

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from .artifacts import StackingArtifact, runtime_versions
from .config import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN, TrainConfig
from .models import fit_safe_oof, make_base_models
from .preprocessing import inverse_target, log_target, validate_features, validate_ids
from .splits import inner_splits, outer_split, prepare_training_order

LOGGER = logging.getLogger(__name__)


def set_seeds(seed: int) -> None:
    """Seed the RNGs actually used; hash seeds must be set before Python starts."""
    random.seed(seed)
    np.random.seed(seed)


def _mae(actual_log: np.ndarray, predicted_log: np.ndarray) -> float:
    return float(mean_absolute_error(inverse_target(actual_log), inverse_target(predicted_log)))


def train_pipeline(train: pd.DataFrame, config: TrainConfig) -> tuple[StackingArtifact, dict[str, object]]:
    """Fit a fold-local stack or explicitly request the original notebook protocol.

    Safe mode selects base models using development OOF targets only. The outer
    holdout is used once to evaluate the selected stack, then all supplied rows
    are available for final fitting. Temporal warmup rows have no OOF features
    and are excluded from both model-selection scoring and meta-regression.
    """
    config.validate()
    validate_ids(train)
    validate_features(train)
    log_target(train)
    if config.protocol == "notebook":
        from .legacy import train_notebook

        return train_notebook(train, config)
    set_seeds(config.seed)
    ordered, split_audit = prepare_training_order(train, config)
    target = log_target(ordered)
    development_index, holdout_index, holdout_audit = outer_split(ordered, config)
    development = ordered.iloc[development_index].reset_index(drop=True)
    holdout = ordered.iloc[holdout_index].reset_index(drop=True)
    development_target, holdout_target = target[development_index], target[holdout_index]
    development_plan = inner_splits(development, config)
    final_plan = inner_splits(ordered, config)
    if development_plan.oof_mask.sum() < 2 or final_plan.oof_mask.sum() < 2:
        raise ValueError("At least two valid OOF rows are required to fit the meta model.")
    base_models = make_base_models(config)
    development_oof: dict[str, np.ndarray] = {}
    holdout_features: dict[str, np.ndarray] = {}
    base_oof_scores: dict[str, float] = {}
    for name, base in base_models.items():
        LOGGER.info("Development phase: %s", name)
        result = fit_safe_oof(
            base, development, development_target,
            plan=development_plan, config=config, evaluation=holdout, retain_models=False,
        )
        development_oof[name] = result.oof
        holdout_features[name] = result.evaluation_mean
        base_oof_scores[name] = _mae(
            development_target[development_plan.oof_mask], result.oof[development_plan.oof_mask, 0]
        )
        del result
    # Stable ranking ties use original model order; outer holdout targets are absent.
    rank_order = sorted(base_oof_scores, key=base_oof_scores.get)
    selected = set(rank_order[:config.best_n])
    selected_names = [name for name in base_models if name in selected]
    selected_oof = np.hstack([development_oof[name] for name in selected_names])
    selected_holdout = np.hstack([holdout_features[name] for name in selected_names])
    validation_meta = LinearRegression().fit(
        selected_oof[development_plan.oof_mask], development_target[development_plan.oof_mask]
    )
    selected_holdout_prediction = validation_meta.predict(selected_holdout)
    selected_mae = _mae(holdout_target, selected_holdout_prediction)
    base_holdout_scores = {name: _mae(holdout_target, values[:, 0]) for name, values in holdout_features.items()}
    signature_columns = [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]
    if config.time_column:
        signature_columns.append(config.time_column)
    signature = hashlib.sha256(pd.util.hash_pandas_object(ordered[signature_columns], index=False).values.tobytes()).hexdigest()
    metrics: dict[str, object] = {
        "config": config.to_dict(),
        "n_rows": len(ordered),
        "feature_columns": list(FEATURE_COLUMNS),
        "training_content_fingerprint": signature,
        "fingerprint_method": "sha256 of pandas row hashes of ID/features/target/timestamp in training order",
        "effective_scaler": {"standard": "StandardScaler", "minmax": "MinMaxScaler", "robust": "RobustScaler"}[config.scaler],
        "base_development_oof_mae": base_oof_scores,
        "base_holdout_mae_diagnostic_only": base_holdout_scores,
        "base_rank_order": rank_order,
        "base_selection_method": "development_valid_oof_exp_round2_mae; no outer holdout targets",
        "selected_model_names": selected_names,
        "validation_model_names": selected_names,
        "validation_selected_models_mae": selected_mae,
        "validation_caveat": "Single outer holdout; repeated tuning on this reported score can overfit it. No claim of universal future performance.",
        "holdout_train_rows": len(development),
        "holdout_validation_rows": len(holdout),
        "development_meta_rows": int(development_plan.oof_mask.sum()),
        "development_warmup_excluded_rows": int((~development_plan.oof_mask).sum()),
        "final_meta_rows": int(final_plan.oof_mask.sum()),
        "final_warmup_excluded_rows": int((~final_plan.oof_mask).sum()),
        "scaling_scope": "each fold's training rows only",
        "unknown_measurement_time": "OrdinalEncoder unknown_value=-1; fitted per training fold",
        "split_audit": split_audit,
        "holdout_split_audit": holdout_audit,
        "development_fold_audit": development_plan.audit,
        "final_fold_audit": final_plan.audit,
        "versions": runtime_versions(),
        "base_estimator_parameters": {name: model.get_params(deep=False) for name, model in base_models.items()},
    }
    del development_oof, holdout_features, selected_oof, selected_holdout, validation_meta
    final_models = {}
    final_oof = []
    for name in selected_names:
        LOGGER.info("Final phase: %s", name)
        result = fit_safe_oof(base_models[name], ordered, target, plan=final_plan, config=config)
        final_models[name] = result.models
        final_oof.append(result.oof)
    final_meta = LinearRegression().fit(np.hstack(final_oof)[final_plan.oof_mask], target[final_plan.oof_mask])
    artifact = StackingArtifact(base_models=final_models, meta_model=final_meta, metadata=metrics)
    artifact.validate()
    return artifact, metrics
