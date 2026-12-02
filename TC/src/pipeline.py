"""Fold-local training by default, with an explicit notebook replay mode."""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from threadpoolctl import threadpool_limits

from .config import TrainingConfig
from .data import split_training_frame, validate_groups, validate_ids
from .features import FeatureEngineer
from .fold_model import FoldLocalStacking
from .metrics import nmae
from .models import StackingEnsemble, make_base_estimators
from .selection import GainFeatureSelector
from .utils import available_column_name, runtime_details, set_seeds


LOGGER = logging.getLogger(__name__)


def make_scaler(name: str) -> StandardScaler | MinMaxScaler:
    """Resolve the original scaler mapping, including its robust alias.

    Args:
        name: standard, minmax, or robust.

    Returns:
        An unfitted scaler. robust intentionally returns MinMaxScaler.
    """
    if name == "standard":
        return StandardScaler()
    if name in {"minmax", "robust"}:
        return MinMaxScaler()
    raise ValueError(f"Unsupported scaler: {name}")


class TCPipeline:
    """Fit either notebook's features/models with fold-local preprocessing.

    Args:
        config: Validated notebook preset and runtime parameters.

    Notes:
        The default fits every supervised or statistical transform on the
        corresponding fold's training data. Explicit legacy mode retains the
        original global preprocessing for comparisons. Evaluate the complete
        stack with evaluation.evaluate_nested_cv, not a meta training score.
    """

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def fit(self, frame: pd.DataFrame) -> TCPipeline:
        """Fit features, selection, scaling and OOF linear stacking.

        Args:
            frame: Training dataframe containing ID, target and raw features.

        Returns:
            This fitted pipeline; ``oof_frame_`` and ``report_`` hold diagnostics.

        Raises:
            ValueError: Invalid inputs or insufficient rows after filtering.
        """
        # A failed refit must never leave an older model available for predict.
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        if not isinstance(self.config, TrainingConfig):
            raise TypeError("config must be a TrainingConfig instance.")
        set_seeds(self.config.seed)
        limit = self.config.n_jobs if self.config.n_jobs > 0 else None
        try:
            with threadpool_limits(limits=limit):
                if self.config.cv_mode == "legacy":
                    warnings.warn(
                        "Legacy mode fits preprocessing before CV and is for notebook replay only. "
                        "Use fold-local mode and evaluate.py for performance assessment.",
                        UserWarning,
                        stacklevel=2,
                    )
                    self._fit_legacy(frame)
                else:
                    self._fit_fold_local(frame)
                self.report_["runtime"] = runtime_details()
                self.report_["native_thread_limit"] = limit
        except Exception:
            for name in list(vars(self)):
                if name.endswith("_"):
                    delattr(self, name)
            raise
        return self

    def _fit_fold_local(self, frame: pd.DataFrame) -> None:
        """Fit inner OOF learners without exposing validation rows to fit()."""
        config = self.config
        raw, target = split_training_frame(
            frame,
            id_column=config.id_column,
            target_column=config.target_column,
            group_column=config.group_column,
        )
        groups = None if config.group_column is None else validate_groups(frame, group_column=config.group_column)
        if config.scaler == "robust":
            warnings.warn(
                "Notebook compatibility: --scaler robust uses MinMaxScaler.",
                UserWarning,
                stacklevel=3,
            )
        ensemble = FoldLocalStacking(config).fit(raw, target, groups=groups)
        self.ensemble_ = ensemble
        self.training_mask_ = np.ones(len(frame), dtype=bool)
        self.selected_features_by_fold_ = [
            list(bundle.preprocessor.selected_features_) for bundle in ensemble.fold_bundles_
        ]
        # This union is informational only. Every fold uses its OWN feature order.
        selected_set = set().union(*[set(names) for names in self.selected_features_by_fold_])
        first_preprocessor = ensemble.fold_bundles_[0].preprocessor
        self.selected_features_ = [
            name for name in first_preprocessor.engineer_.output_features_ if name in selected_set
        ]
        self.selector_ = None
        self.engineer_ = None
        self.scaler_ = None
        self.oof_frame_ = frame.loc[:, [config.id_column, config.target_column]].reset_index(drop=True).copy()
        diagnostics = {}
        oof_columns = {}
        for index, name in enumerate(ensemble.estimator_names_):
            values = ensemble.oof_predictions_[:, index]
            column = available_column_name(f"oof_{name}", self.oof_frame_.columns)
            self.oof_frame_[column] = values
            oof_columns[name] = column
            diagnostics[name] = nmae(target, values) if np.any(target != 0) else None
        fold_summary = [
            {name: value for name, value in detail.items() if not name.endswith("_indices")}
            for detail in ensemble.fold_details_
        ]
        engineer = first_preprocessor.engineer_
        self.report_ = {
            "config": config.to_dict(),
            "rows_input": len(frame),
            "rows_used": len(frame),
            "rows_removed_at_target_max": 0,
            "baseline_filter_scope": "training_fold_only" if config.variant == "baseline" and config.filter_max_target else "disabled",
            "splitter": "GroupKFold" if groups is not None else "KFold",
            "group_count": None if groups is None else len(pd.unique(groups)),
            "input_features": list(raw.columns),
            "engineered_features": engineer.output_features_,
            "selected_features": self.selected_features_,
            "selected_features_semantics": "informational_union_not_a_shared_model_input",
            "selected_features_by_fold": self.selected_features_by_fold_,
            "feature_definitions": engineer.feature_definitions_,
            "unmatched_feature_groups": engineer.unmatched_groups_,
            "scaler_class": type(first_preprocessor.scaler_).__name__,
            "base_estimator_order": ensemble.estimator_names_,
            "fold_model_count": sum(len(bundle.estimators) for bundle in ensemble.fold_bundles_),
            "folds": fold_summary,
            "base_oof_nmae_diagnostic_only": diagnostics,
            "oof_columns": oof_columns,
            "meta_coefficients": ensemble.meta_model_.coef_.tolist(),
            "meta_intercept": float(ensemble.meta_model_.intercept_),
            "validation_notes": [
                "Every fold preprocessor and model is fitted only on that fold's training rows.",
                "Baseline maximum-target filtering never removes validation rows.",
                "OOF predictions train the meta model; they are not an independent score of the stack.",
                "Use evaluate.py for outer-held-out predictions of the complete pipeline.",
                "Row-wise KFold assumes independent rows; use group_column for related entities.",
            ],
        }
        LOGGER.info(
            "Fold-local training complete: rows=%d folds=%d base models=%d",
            len(frame), config.cv, self.report_["fold_model_count"],
        )

    def _fit_legacy(self, frame: pd.DataFrame) -> None:
        """Replay the original notebooks for explicit compatibility checks."""
        config = self.config
        raw_features, all_targets = split_training_frame(
            frame, id_column=config.id_column, target_column=config.target_column
        )
        keep = np.ones(len(frame), dtype=bool)
        if config.variant == "baseline" and config.filter_max_target:
            keep = all_targets != all_targets.max()
        target = all_targets[keep]
        if len(target) < config.cv:
            raise ValueError(
                f"Need at least cv={config.cv} training rows after notebook filtering; "
                f"retained {len(target)} of {len(frame)}. baseline removes every row "
                "equal to the maximum target."
            )
        if config.scaler == "robust":
            warnings.warn(
                "Notebook compatibility: --scaler robust uses MinMaxScaler, "
                "as in the supplied executable code.",
                UserWarning,
                stacklevel=2,
            )
        LOGGER.info("Preset=%s seed=%d rows=%d (removed=%d)", config.variant, config.seed, len(target), int((~keep).sum()))
        engineer = FeatureEngineer(config.variant)
        engineered = engineer.fit_transform(raw_features.iloc[np.flatnonzero(keep)])
        selector: GainFeatureSelector | None = None
        if config.variant == "feature-engineering":
            # Cell 21: first scale all engineered columns, then select by gain.
            selection_scaler = make_scaler(config.scaler)
            selection_frame = pd.DataFrame(
                selection_scaler.fit_transform(engineered), columns=engineered.columns
            )
            selector = GainFeatureSelector(
                n_iterations=config.selection_iterations,
                sample_size=config.selection_sample_size,
                top_k=config.selection_top_k,
                sampling_seed=config.selection_seed,
                model_seed=config.seed,
                n_jobs=config.n_jobs,
            ).fit(selection_frame, target)
            selected = list(selector.selected_features_)
            del selection_frame, selection_scaler
        else:
            selected = list(engineered.columns)
        # Cell 22 (FE), cell 9 (baseline): fit globally before the original KFold.
        scaler = make_scaler(config.scaler)
        matrix = scaler.fit_transform(engineered.loc[:, selected])
        if not np.isfinite(matrix).all():
            raise ValueError("Scaling produced nonfinite values; inspect feature magnitudes.")
        ensemble = StackingEnsemble(
            make_base_estimators(config.variant, config.seed, config.n_jobs),
            n_splits=config.cv,
            seed=config.seed,
        ).fit(matrix, target)
        self.engineer_ = engineer
        self.selector_ = selector
        self.selected_features_ = selected
        self.scaler_ = scaler
        self.ensemble_ = ensemble
        self.training_mask_ = keep
        kept_rows = frame.iloc[np.flatnonzero(keep)]
        self.oof_frame_ = kept_rows.loc[:, [config.id_column, config.target_column]].reset_index(drop=True).copy()
        diagnostics: dict[str, float | None] = {}
        oof_columns = {}
        for index, name in enumerate(ensemble.estimator_names_):
            predicted = ensemble.oof_predictions_[:, index]
            column = available_column_name(f"oof_{name}", self.oof_frame_.columns)
            self.oof_frame_[column] = predicted
            oof_columns[name] = column
            diagnostics[name] = nmae(target, predicted) if np.any(target != 0) else None
        self.report_: dict[str, Any] = {
            "config": config.to_dict(),
            "rows_input": len(frame),
            "rows_used": int(keep.sum()),
            "rows_removed_at_target_max": int((~keep).sum()),
            "input_features": engineer.input_features_,
            "engineered_features": engineer.output_features_,
            "selected_features": selected,
            "feature_definitions": engineer.feature_definitions_,
            "unmatched_feature_groups": engineer.unmatched_groups_,
            "scaler_class": type(scaler).__name__,
            "base_estimator_order": ensemble.estimator_names_,
            "fold_model_count": sum(len(models) for models in ensemble.fold_models_),
            "base_oof_nmae_diagnostic_only": diagnostics,
            "oof_columns": oof_columns,
            "meta_coefficients": ensemble.meta_model_.coef_.tolist(),
            "meta_intercept": float(ensemble.meta_model_.intercept_),
            "validation_notes": [
                "Scaler is fitted globally before KFold to preserve the notebooks.",
                "FE gain selection uses all training labels before KFold.",
                "baseline removes all target-maximum rows before KFold.",
                "Base OOF diagnostics are not leakage-free validation of the complete pipeline.",
                "No independent stacked-model validation score is claimed.",
            ],
        }
        LOGGER.info("Selected %d/%d features; saved fold models=%d", len(selected), engineered.shape[1], self.report_["fold_model_count"])

    def predict(self, frame: pd.DataFrame, *, batch_size: int | None = None) -> np.ndarray:
        """Predict with saved transformations and mean fold-model predictions.

        Args:
            frame: Raw test rows including ID but excluding target.
            batch_size: Optional positive row batch size to bound working memory.

        Returns:
            Predictions in the same row order as the input.

        Raises:
            RuntimeError: The pipeline has not been fitted.
            ValueError: Test schema, IDs, values, or batch size are invalid.
        """
        if not hasattr(self, "ensemble_"):
            raise RuntimeError("TCPipeline must be fitted before predict().")
        validate_ids(frame, id_column=self.config.id_column)
        if self.config.target_column in frame:
            raise ValueError(f"Test data must not include target column {self.config.target_column!r}.")
        if batch_size is not None and (
            not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer.")
        excluded = [self.config.id_column]
        if self.config.group_column is not None and self.config.group_column in frame:
            validate_groups(frame, group_column=self.config.group_column)
            excluded.append(self.config.group_column)
        raw = frame.drop(columns=excluded)
        step = len(raw) if batch_size is None else batch_size
        predictions = np.empty(len(raw), dtype=np.float64)
        limit = self.config.n_jobs if self.config.n_jobs > 0 else None
        with threadpool_limits(limits=limit):
            for start in range(0, len(raw), step):
                end = min(start + step, len(raw))
                if self.config.cv_mode == "fold-local":
                    predictions[start:end] = self.ensemble_.predict(raw.iloc[start:end])
                else:
                    engineered = self.engineer_.transform(raw.iloc[start:end])
                    matrix = self.scaler_.transform(engineered.loc[:, self.selected_features_])
                    predictions[start:end] = self.ensemble_.predict(matrix)
        if not np.isfinite(predictions).all():
            raise ValueError("Model produced nonfinite predictions.")
        return predictions
