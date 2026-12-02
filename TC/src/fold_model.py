"""Stacking whose supervised selection and preprocessing stay inside each fold."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .config import TrainingConfig
from .features import FeatureEngineer, _validate_frame
from .models import _prediction_vector, make_base_estimators
from .selection import GainFeatureSelector

LOGGER = logging.getLogger(__name__)


def _make_scaler(name: str) -> StandardScaler | MinMaxScaler:
    """Preserve the notebook scaler mapping, including the legacy robust alias."""
    if name == "standard":
        return StandardScaler()
    if name in {"minmax", "robust"}:
        return MinMaxScaler()
    raise ValueError(f"Unsupported scaler: {name!r}.")


def _target_vector(y: np.ndarray, rows: int) -> np.ndarray:
    """Validate positional, real-valued regression targets."""
    if np.iscomplexobj(y):
        raise ValueError("Targets must be real numbers, not complex values.")
    try:
        values = np.asarray(y, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Targets must contain numeric values.") from exc
    if values.shape != (rows,) or not np.isfinite(values).all():
        raise ValueError("Targets must be a finite 1D array with one value per input row.")
    return values


class FoldPreprocessor:
    """Learn features, optional gain selection and scalers on one training fold.

    Args:
        config: Training configuration. The original feature formulas and scaler
            alias remain unchanged; only the scope of fitted statistics changes.

    Notes:
        The first FE scaler is used only for gain selection. The final scaler
        is fitted on the selected, unscaled engineered features. No training
        matrix or target array is retained after fitting.
    """

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        """Fit using this fold's training rows and return their transformed matrix.

        Args:
            X: Raw numerical features from the fold's retained training rows.
            y: Targets for those same rows in positional order.

        Returns:
            Selected and scaled training features.
        """
        for name in tuple(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        target = _target_vector(y, len(X))
        engineer = FeatureEngineer(self.config.variant)
        engineered = engineer.fit_transform(X)
        selector = None
        selection_scaler = None
        if self.config.variant == "feature-engineering":
            selection_scaler = _make_scaler(self.config.scaler)
            selection_frame = pd.DataFrame(
                selection_scaler.fit_transform(engineered),
                columns=engineered.columns,
                index=engineered.index,
            )
            selector = GainFeatureSelector(
                n_iterations=self.config.selection_iterations,
                sample_size=self.config.selection_sample_size,
                top_k=self.config.selection_top_k,
                sampling_seed=self.config.selection_seed,
                model_seed=self.config.seed,
                n_jobs=self.config.n_jobs,
                deterministic=True,
                stable_ranking=True,
            ).fit(selection_frame, target)
            selected = list(selector.selected_features_)
        else:
            selected = list(engineered.columns)
        scaler = _make_scaler(self.config.scaler)
        matrix = scaler.fit_transform(engineered.loc[:, selected])
        if not np.isfinite(matrix).all():
            raise ValueError("Fold scaling produced nonfinite values; inspect feature magnitudes.")
        self.engineer_ = engineer
        self.selector_ = selector
        self.selection_scaler_ = selection_scaler
        self.selected_features_ = selected
        self.scaler_ = scaler
        self.input_features_ = list(engineer.input_features_)
        return matrix

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "FoldPreprocessor":
        """Fit this fold's transformations without retaining transformed rows."""
        self.fit_transform(X, y)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Apply saved fold transformations without refitting on new rows.

        Args:
            X: Raw rows with the fitted feature set, in any column order.

        Returns:
            A finite matrix with the fold's selected feature order.
        """
        if not hasattr(self, "scaler_"):
            raise NotFittedError("FoldPreprocessor must be fitted before transform.")
        engineered = self.engineer_.transform(X)
        matrix = self.scaler_.transform(engineered.loc[:, self.selected_features_])
        if not np.isfinite(matrix).all():
            raise ValueError("Fold scaling produced nonfinite inference values.")
        return matrix


@dataclass
class FoldBundle:
    """A fold's preprocessing state and models in the shared estimator order."""

    preprocessor: FoldPreprocessor
    estimators: list[BaseEstimator]


class FoldLocalStacking:
    """Generate base OOF predictions without fitting on held-out rows or labels.

    Args:
        config: Settings with ``cv_mode='fold-local'``.

    Notes:
        Every validation row is retained, including target maxima. The optional
        baseline maximum-target filter acts only on each fold's training rows.
        The linear meta-model is fitted to the completed OOF matrix; its fit
        score is not an independently validated stacked-model score.
    """

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def fit(
        self, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray | None = None
    ) -> "FoldLocalStacking":
        """Fit fold-specific preprocessing, base models, and a linear meta-model.

        Args:
            X: Raw features without ID, target, or grouping columns.
            y: Positional regression targets for every input row.
            groups: Optional group labels. A group cannot cross a fold boundary.

        Returns:
            This fitted ensemble.

        Raises:
            ValueError: If CV cannot be formed or filtering removes a training fold.
        """
        for name in tuple(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        if self.config.cv_mode != "fold-local":
            raise ValueError("FoldLocalStacking requires cv_mode='fold-local'.")
        _validate_frame(X, context="Fold-local training features")
        target = _target_vector(y, len(X))
        if len(X) < self.config.cv:
            raise ValueError(f"Need at least cv={self.config.cv} rows; received {len(X)}.")
        if self.config.group_column is not None and groups is None:
            raise ValueError("Configured group_column requires one group label per training row.")
        encoded_groups = None
        if groups is not None:
            labels = np.asarray(groups)
            if labels.shape != (len(X),) or pd.isna(labels).any():
                raise ValueError("groups must be a non-null 1D array with one label per row.")
            try:
                encoded_groups, unique_groups = pd.factorize(labels, sort=False)
            except TypeError as exc:
                raise ValueError("Group labels must be scalar, hashable values.") from exc
            if len(unique_groups) < self.config.cv:
                raise ValueError(
                    f"GroupKFold needs at least cv={self.config.cv} distinct groups; "
                    f"received {len(unique_groups)}."
                )
            splitter = GroupKFold(
                n_splits=self.config.cv, shuffle=True, random_state=self.config.seed
            )
            splits = splitter.split(X, target, encoded_groups)
            splitter_name = "GroupKFold"
        else:
            splitter = KFold(
                n_splits=self.config.cv, shuffle=True, random_state=self.config.seed
            )
            splits = splitter.split(X, target)
            splitter_name = "KFold"

        prototypes = make_base_estimators(
            self.config.variant, self.config.seed, self.config.n_jobs
        )
        names = [name for name, _ in prototypes]
        if not names or len(set(names)) != len(names):
            raise ValueError("Base estimators require distinct, nonempty names.")
        oof = np.full((len(X), len(prototypes)), np.nan, dtype=np.float64)
        coverage = np.zeros(len(X), dtype=np.int8)
        bundles: list[FoldBundle] = []
        details: list[dict[str, Any]] = []
        for fold, (train_indices, valid_indices) in enumerate(splits, start=1):
            fit_indices = train_indices
            filter_threshold = None
            if self.config.variant == "baseline" and self.config.filter_max_target:
                fold_target = target[train_indices]
                filter_threshold = float(fold_target.max())
                fit_indices = train_indices[fold_target != filter_threshold]
                if len(fit_indices) == 0:
                    raise ValueError(
                        f"Fold {fold}: baseline maximum-target filtering removed every "
                        "training row. Use --keep-max-target or supply varying targets."
                    )
            LOGGER.info(
                "Fold %d/%d: train=%d retained=%d validation=%d",
                fold, self.config.cv, len(train_indices), len(fit_indices), len(valid_indices),
            )
            preprocessor = FoldPreprocessor(self.config)
            train_matrix = preprocessor.fit_transform(X.iloc[fit_indices], target[fit_indices])
            valid_matrix = preprocessor.transform(X.iloc[valid_indices])
            estimators = []
            for column, (name, prototype) in enumerate(prototypes):
                LOGGER.info("Fold %d/%d: fitting %s", fold, self.config.cv, name)
                estimator = clone(prototype)
                estimator.fit(train_matrix, target[fit_indices])
                oof[valid_indices, column] = _prediction_vector(estimator, valid_matrix)
                estimators.append(estimator)
            coverage[valid_indices] += 1
            bundles.append(FoldBundle(preprocessor=preprocessor, estimators=estimators))
            item: dict[str, Any] = {
                "fold": fold,
                "splitter": splitter_name,
                "rows_train": len(train_indices),
                "rows_fit": len(fit_indices),
                "rows_removed_at_target_max": len(train_indices) - len(fit_indices),
                "target_max_filter_threshold": filter_threshold,
                "rows_valid": len(valid_indices),
                "train_indices": train_indices.tolist(),
                "fit_indices": fit_indices.tolist(),
                "valid_indices": valid_indices.tolist(),
                "selected_features": list(preprocessor.selected_features_),
            }
            if encoded_groups is not None:
                item["train_group_count"] = int(np.unique(encoded_groups[train_indices]).size)
                item["valid_group_count"] = int(np.unique(encoded_groups[valid_indices]).size)
            details.append(item)

        if not np.all(coverage == 1) or not np.isfinite(oof).all():
            raise RuntimeError("Every input row must receive exactly one finite OOF prediction.")
        meta_model = LinearRegression().fit(oof, target)
        self.estimator_names_ = names
        self.fold_bundles_ = bundles
        self.oof_predictions_ = oof
        self.meta_model_ = meta_model
        self.fold_details_ = details
        self.n_features_in_ = X.shape[1]
        self.raw_features_ = list(X.columns)
        self.training_mask_ = np.ones(len(X), dtype=bool)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Average each base model's predictions across its saved fold bundles.

        Args:
            X: Raw numerical features with the original fitted schema.

        Returns:
            One averaged column per base estimator. Memory does not grow with
            the number of folds apart from the fitted models themselves.
        """
        if not hasattr(self, "meta_model_"):
            raise NotFittedError("FoldLocalStacking must be fitted before inference.")
        _validate_frame(X, context="Fold-local prediction features")
        missing = [name for name in self.raw_features_ if name not in X]
        extra = [name for name in X if name not in self.raw_features_]
        if missing or extra:
            raise ValueError(f"Feature schema mismatch: missing={missing}, unexpected={extra}.")
        result = np.zeros((len(X), len(self.estimator_names_)), dtype=np.float64)
        for bundle in self.fold_bundles_:
            matrix = bundle.preprocessor.transform(X)
            for column, estimator in enumerate(bundle.estimators):
                result[:, column] += _prediction_vector(estimator, matrix)
        result /= len(self.fold_bundles_)
        if not np.isfinite(result).all():
            raise ValueError("Averaging fold predictions produced nonfinite values.")
        return result

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict by applying the linear meta-model to averaged fold outputs."""
        meta_features = self.transform(X)
        values = np.asarray(self.meta_model_.predict(meta_features), dtype=np.float64)
        if values.shape != (len(X),) or not np.isfinite(values).all():
            raise ValueError("The meta-model returned invalid predictions.")
        return values
