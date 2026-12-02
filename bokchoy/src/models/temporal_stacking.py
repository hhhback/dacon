"""Nested, time-ordered OOF stacking with fold-owned preprocessing."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression

from ..splitting import expanding_date_splits
from ..targets import TargetTransform
from .stacking import MODEL_NAMES, make_estimator

if TYPE_CHECKING:
    from ..config import ExperimentConfig
    from ..temporal_data import DailySample, TemporalPreprocessor


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    if actual.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("Temporal stacking produced invalid prediction shape or values")
    with np.errstate(over="raise", invalid="raise"):
        try:
            return float(np.sqrt(np.mean(np.square(actual - predicted))))
        except FloatingPointError as exc:
            raise ValueError("Temporal stacking RMSE overflowed") from exc


def _labels(samples: Sequence[DailySample]) -> np.ndarray:
    try:
        values = np.asarray([sample.y for sample in samples], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Every training sample needs a finite numeric target") from exc
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Every training sample needs a finite numeric target")
    return values


def _clean_training_labels(samples: Sequence[DailySample], weight: float | None) -> np.ndarray:
    """Clean only available training-prefix labels, separately within each case."""
    cleaned = _labels(samples).copy()
    if weight is None:
        return cleaned
    cases: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        cases.setdefault(sample.case_id, []).append(index)
    for indices in cases.values():
        ordered = sorted(indices, key=lambda index: samples[index].target_time)
        values = pd.Series(cleaned[ordered], dtype=float)
        q25, q75 = values.quantile([0.25, 0.75])
        spread = (q75 - q25) * weight
        values = values.mask((values < q25 - spread) | (values > q75 + spread))
        values = values.interpolate().ffill().bfill()
        if values.isna().any():
            raise ValueError("Training target IQR cleaning left a case without usable labels")
        cleaned[ordered] = values.to_numpy(dtype=np.float64)
    return cleaned


@dataclass
class _TemporalFold:
    """Keep preprocessing, target-domain transform and models from one cutoff."""

    preprocessor: TemporalPreprocessor
    target: TargetTransform
    models: dict[str, Any]

    def predictions(self, samples: Sequence[DailySample], names: Sequence[str]) -> np.ndarray:
        """Transform inputs once and return candidate predictions in rate units."""
        features = np.asarray(self.preprocessor.transform(list(samples)))
        if features.ndim != 2 or features.shape[0] != len(samples) or not np.isfinite(features).all():
            raise ValueError("Temporal stacking preprocessing must produce a finite 2D matrix")
        result = np.empty((len(samples), len(names)), dtype=np.float64)
        for column, name in enumerate(names):
            prediction = np.asarray(self.models[name].predict(features), dtype=np.float64)
            if prediction.ndim == 2 and prediction.shape[1] == 1:
                prediction = prediction[:, 0]
            if prediction.shape != (len(samples),):
                raise ValueError(f"Model {name!r} returned the wrong number of predictions")
            result[:, column] = self.target.inverse(prediction)
        return result


class TemporalStackingEnsemble:
    """Fit original stacking structures using past-only, nested OOF predictions.

    The last inner fold is a tuning block for candidate ranking and prefix
    selection. Selection meta models use earlier covered OOF rows only. The
    final meta model uses all genuinely covered OOF rows and raw targets.
    Initial warm-up rows are excluded rather than filled with zeros or fitted
    predictions. Caller-owned outer future folds supply independent evaluation.

    Every inner fold owns its input preprocessing, IQR statistics, scaler and
    target transform. Candidate predictions are inverse-transformed before
    combining them, so different fold transforms never mix target scales.

    Args:
        config: A temporal tutorial or flow_stacking configuration.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = deepcopy(config)

    def _configuration(self) -> list[str]:
        cfg = self.config
        cfg.validate()
        if cfg.family != "stacking" or cfg.protocol != "temporal":
            raise ValueError("TemporalStackingEnsemble requires a temporal stacking experiment")
        if cfg.inner_folds < 2:
            raise ValueError("At least two inner folds are needed for temporal meta-model selection")
        names = list(MODEL_NAMES if cfg.model_names is None else cfg.model_names)
        if not names or len(set(names)) != len(names) or any(name not in MODEL_NAMES for name in names):
            raise ValueError(f"Choose unique stacking candidates from {list(MODEL_NAMES)}")
        return names

    def _meta_features(self, predictions: np.ndarray) -> np.ndarray:
        return predictions.mean(axis=1, keepdims=True) if self.config.experiment == "flow_stacking" else predictions

    def fit(self, samples: Sequence[DailySample]) -> TemporalStackingEnsemble:
        """Fit on labeled samples available strictly before an outer cutoff.

        Args:
            samples: Training DailySample instances; validation labels must not
                be passed by the outer pipeline.

        Returns:
            This fitted estimator with JSON-compatible report_ diagnostics.

        Raises:
            ValueError: Invalid samples, insufficient temporal history, invalid
                model output, or a failed candidate fit.
            ImportError: A requested optional estimator is unavailable.
        """
        from ..temporal_data import TemporalPreprocessor

        names = self._configuration()
        samples = list(samples)
        labels = _labels(samples)
        identities = [(sample.case_id, sample.target_time) for sample in samples]
        if len(set(identities)) != len(identities):
            raise ValueError("Duplicate case/target-time samples in temporal stacking")
        if any(sample.row_index is None for sample in samples):
            raise ValueError("History-only samples cannot be training targets")
        cfg = self.config
        splits = expanding_date_splits(
            [sample.target_time for sample in samples], cfg.inner_folds, cfg.gap_days,
            [sample.source_start for sample in samples], [sample.source_end for sample in samples],
            cfg.purge_overlap,
        )
        # Resolve requested dependencies before beginning any candidate fitting.
        for name in names:
            make_estimator(name, cfg.seed, cfg.n_jobs)
        if "knn" in names and min(len(train) for train, _ in splits) < 5:
            raise ValueError("Original knn needs at least five training rows in every temporal fold")
        oof = np.full((len(samples), len(names)), np.nan, dtype=np.float64)
        fold_ids = np.full(len(samples), -1, dtype=np.int64)
        fitted: list[_TemporalFold] = []
        diagnostics: list[dict[str, Any]] = []
        for fold_id, (train_indices, valid_indices) in enumerate(splits):
            train_samples = [samples[index] for index in train_indices]
            valid_samples = [samples[index] for index in valid_indices]
            preprocessor = TemporalPreprocessor(cfg).fit(train_samples)
            X_train = np.asarray(preprocessor.transform(train_samples))
            if X_train.ndim != 2 or X_train.shape[0] != len(train_samples) or not np.isfinite(X_train).all():
                raise ValueError("Temporal stacking requires finite tabular features")
            train_labels = _clean_training_labels(train_samples, cfg.target_outlier_iqr)
            transform = TargetTransform(cfg.target_transform, cfg.target_iqr, cfg.target_clip).fit(train_labels)
            transformed_y = transform.transform(train_labels)
            models = {}
            for name in names:
                estimator = make_estimator(name, (cfg.seed + fold_id) % (2**32), cfg.n_jobs)
                try:
                    estimator.fit(X_train, transformed_y)
                except (ValueError, RuntimeError) as exc:
                    raise ValueError(f"Temporal candidate {name!r}, inner fold {fold_id}, failed: {exc}") from exc
                models[name] = estimator
            state = _TemporalFold(preprocessor, transform, models)
            # Filling validation in isolation would reset each case's leading
            # missing value to its training median. All earlier observations
            # are available at this cutoff even when their labels were purged.
            # Transform the chronological prefix, then retain validation rows;
            # statistics still come exclusively from train_samples above.
            last_validation_time = max(sample.target_time for sample in valid_samples)
            prefix_indices = [index for index, sample in enumerate(samples)
                              if sample.target_time <= last_validation_time]
            prefix_positions = {index: position for position, index in enumerate(prefix_indices)}
            prefix_predictions = state.predictions([samples[index] for index in prefix_indices], names)
            predictions = prefix_predictions[[prefix_positions[int(index)] for index in valid_indices]]
            if np.any(fold_ids[valid_indices] >= 0):
                raise ValueError("Temporal validation rows overlap between folds")
            oof[valid_indices] = predictions
            fold_ids[valid_indices] = fold_id
            fitted.append(state)
            diagnostics.append({
                "fold": fold_id,
                "n_train": len(train_indices), "n_validation": len(valid_indices),
                "validation_context_rows": len(prefix_indices),
                "train_target_max": max(s.target_time for s in train_samples).isoformat(),
                "validation_target_min": min(s.target_time for s in valid_samples).isoformat(),
                "validation_target_max": max(s.target_time for s in valid_samples).isoformat(),
                "train_source_end_max": max(s.source_end for s in train_samples).isoformat(),
                "validation_source_start_min": min(s.source_start for s in valid_samples).isoformat(),
                "validation_source_end_min": min(s.source_end for s in valid_samples).isoformat(),
                "feature_names": list(preprocessor.feature_names_),
                "target_transform": transform.to_dict(),
            })
        covered = fold_ids >= 0
        if not np.isfinite(oof[covered]).all() or not np.isnan(oof[~covered]).all():
            raise ValueError("Temporal OOF coverage is inconsistent")
        tuning = fold_ids == len(splits) - 1
        selection_training = covered & ~tuning
        if not selection_training.any() or not tuning.any():
            raise ValueError("Need earlier covered OOF rows and a distinct last-fold tuning block")
        base_scores = {name: _rmse(labels[tuning], oof[tuning, column]) for column, name in enumerate(names)}
        ranked = sorted(range(len(names)), key=lambda column: (base_scores[names[column]], column))
        candidates = ranked[:min(cfg.best_n, len(names))]
        counts = range(1, len(candidates) + 1) if cfg.experiment == "flow_stacking" else [len(candidates)]
        prefix_scores: dict[str, float] = {}
        for count in counts:
            columns = candidates[:count]
            selection_model = LinearRegression(n_jobs=cfg.n_jobs)
            selection_model.fit(self._meta_features(oof[selection_training][:, columns]), labels[selection_training])
            predicted = selection_model.predict(self._meta_features(oof[tuning][:, columns]))
            prefix_scores[str(count)] = _rmse(labels[tuning], np.asarray(predicted).reshape(-1))
        selected_count = int(min(prefix_scores, key=lambda key: (prefix_scores[key], int(key))))
        selected_columns = candidates[:selected_count]
        selected_names = [names[column] for column in selected_columns]
        meta = LinearRegression(n_jobs=cfg.n_jobs)
        meta.fit(self._meta_features(oof[covered][:, selected_columns]), labels[covered])
        for state in fitted:
            state.models = {name: state.models[name] for name in selected_names}
        self.selected_names_ = selected_names
        self.fold_models_ = fitted
        self.meta_model_ = meta
        self.oof_mask_ = covered
        self.oof_fold_ids_ = fold_ids
        self.oof_predictions_ = oof[:, selected_columns]
        self.fold_feature_names_ = [list(state.preprocessor.feature_names_) for state in fitted]
        self.feature_names_ = sorted({name for columns in self.fold_feature_names_ for name in columns})
        self.report_ = {
            "protocol": "temporal", "candidate_names": names, "selected_names": selected_names,
            "meta_mode": "mean" if cfg.experiment == "flow_stacking" else "concat",
            "base_tuning_rmse_rate": base_scores,
            "prefix_tuning_rmse_rate": prefix_scores,
            "selection_tuning_rmse_rate": prefix_scores[str(selected_count)],
            "tuning_rows": int(tuning.sum()), "selection_meta_train_rows": int(selection_training.sum()),
            "meta_train_rows": int(covered.sum()), "warmup_rows_excluded": int((~covered).sum()),
            "inner_folds": diagnostics, "gap_days": cfg.gap_days, "purge_overlap": cfg.purge_overlap,
            "seed": cfg.seed, "target_evaluation_scale": "raw_rate",
            "notes": [
                "Every inner fold owns input preprocessing, scaler and target transforms fitted on its past rows only.",
                "Initial warm-up rows have no OOF prediction and are excluded from both selection and final meta fitting.",
                "Candidate and prefix scores use the last inner fold and are tuning diagnostics, not final evaluation.",
                "Independent outer future samples must be evaluated by the caller; their labels are never supplied to fit.",
                "Final meta fitting uses raw labels, and base predictions are inverted per fold before averaging.",
            ],
        }
        return self

    def predict(self, samples: Sequence[DailySample]) -> np.ndarray:
        """Return raw-rate predictions using saved fold-specific state.

        Each fold transforms samples using its own training feature schema.
        Caller-owned outer/inference checks enforce that samples follow the
        artifact's training cutoff; historical diagnostics may call this API.
        """
        if not hasattr(self, "meta_model_"):
            raise NotFittedError("Fit TemporalStackingEnsemble before prediction")
        samples = list(samples)
        if not samples:
            return np.empty(0, dtype=np.float64)
        predictions = np.zeros((len(samples), len(self.selected_names_)), dtype=np.float64)
        for state in self.fold_models_:
            predictions += state.predictions(samples, self.selected_names_) / len(self.fold_models_)
        result = np.asarray(self.meta_model_.predict(self._meta_features(predictions)), dtype=np.float64)
        if result.shape != (len(samples),) or not np.isfinite(result).all():
            raise ValueError("Temporal meta estimator produced invalid predictions")
        return result
