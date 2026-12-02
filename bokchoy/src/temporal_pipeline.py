"""Chronological evaluation with fold-local learning and causal inference."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import gc
import logging

import joblib
import numpy as np
import pandas as pd

from .artifacts import artifact_file, write_json
from .config import ExperimentConfig, make_config
from .data import PreparedCase, iter_cases, load_cases, write_submissions
from .preprocessing import load_weather
from .splitting import expanding_date_splits
from .targets import TargetTransform
from .temporal_data import DailySample, TemporalPreprocessor, build_daily_samples
from .temporal_windows import CausalWindowPlan, enforce_tensor_budget, make_training_dataset, predict_batches

LOGGER = logging.getLogger(__name__)


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual, predicted = np.asarray(actual, dtype=np.float64), np.asarray(predicted, dtype=np.float64)
    if actual.shape != predicted.shape or not actual.size or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics need aligned finite nonempty vectors")
    # Scaling avoids overflow while squaring large but finite errors.
    errors = actual - predicted
    scale = float(np.max(np.abs(errors)))
    result = 0.0 if scale == 0 else scale * float(np.sqrt(np.mean((errors / scale) ** 2)))
    if not np.isfinite(result):
        raise ValueError("Metric overflow; inspect the target and prediction scale")
    return result


def _training_targets(samples: list[DailySample], config: ExperimentConfig) -> np.ndarray:
    """Apply optional source label cleaning only to available training labels."""
    y = np.asarray([sample.y for sample in samples], dtype=np.float64)
    if not np.isfinite(y).all():
        raise ValueError("Training targets must be finite")
    if config.target_outlier_iqr is not None:
        groups: dict[str, list[int]] = {}
        for index, sample in enumerate(samples):
            groups.setdefault(sample.case_id, []).append(index)
        for indices in groups.values():
            indices.sort(key=lambda index: samples[index].target_time)
            values = pd.Series(y[indices])
            lower, upper = values.quantile([0.25, 0.75])
            spread = (upper - lower) * config.target_outlier_iqr
            cleaned = values.mask((values < lower - spread) | (values > upper + spread))
            y[indices] = cleaned.interpolate().bfill().ffill().to_numpy()
    if not np.isfinite(y).all():
        raise ValueError("Training target cleaning left an unresolved missing value")
    return y


def _fit_deep_fold(
    samples: list[DailySample], plan: CausalWindowPlan, training_rows: np.ndarray,
    validation_rows: np.ndarray, cfg: ExperimentConfig, stage: Path, fold_id: int,
) -> tuple[dict[str, Any], np.ndarray | None]:
    from .models.deep import build_model, compile_model, require_tensorflow, set_tf_seed

    tf = require_tensorflow()
    tf.keras.backend.clear_session()
    set_tf_seed((cfg.seed + fold_id) % (2**32), cfg.deterministic)
    context_rows = np.unique(plan.history_indices[training_rows].ravel())
    transformer = TemporalPreprocessor(cfg).fit([samples[int(i)] for i in context_rows])
    latest = max(samples[int(i)].target_time for i in np.concatenate([training_rows, validation_rows]))
    prefix_global = [i for i, sample in enumerate(samples) if sample.target_time <= latest]
    prefix = [samples[i] for i in prefix_global]
    local = {original: position for position, original in enumerate(prefix_global)}
    local_train = np.asarray([local[int(i)] for i in training_rows], dtype=np.int64)
    local_val = np.asarray([local[int(i)] for i in validation_rows], dtype=np.int64)
    enforce_tensor_budget((len(prefix), cfg.samples_per_day, len(transformer.feature_names_)), cfg)
    values = transformer.transform(prefix)
    local_plan = CausalWindowPlan(prefix, cfg.window_width)
    y_raw = _training_targets([samples[int(i)] for i in training_rows], cfg)
    target = TargetTransform(cfg.target_transform, cfg.target_iqr, cfg.target_clip).fit(y_raw)
    y = target.transform(y_raw)
    first = local_plan.batch(values, local_train[:1], layout=cfg.window_layout, output_2d=cfg.model == "textcnn2d")
    model = build_model(cfg.model, tuple(first.shape[1:]))
    compile_model(model, cfg.learning_rate, cfg.decay_steps)
    dataset = make_training_dataset(values, local_plan, local_train, y, cfg, (cfg.seed + fold_id) % (2**32))
    LOGGER.info("Temporal fold %d: train=%d, future validation=%d, features=%d", fold_id, len(training_rows), len(validation_rows), len(transformer.feature_names_))
    # Outer validation is never passed to fit/callbacks. Fixed epochs avoid using
    # the reported future evaluation to choose a checkpoint or stopping epoch.
    history = model.fit(dataset, epochs=cfg.epochs, verbose=2, shuffle=False,
                        callbacks=[tf.keras.callbacks.TerminateOnNaN()])
    if len(history.history["loss"]) != cfg.epochs or not np.isfinite(history.history["loss"]).all():
        raise ValueError("Temporal training stopped early or produced nonfinite loss; no artifact will be published")
    predictions = None
    if len(local_val):
        predictions = target.inverse(predict_batches(model, values, local_plan, local_val, cfg, cfg.batch_size))
    weights = f"fold_{fold_id:02d}.weights.h5"
    transformer_name, target_name = f"fold_{fold_id:02d}_preprocessor.joblib", f"fold_{fold_id:02d}_target.joblib"
    model.save_weights(str(stage / weights))
    joblib.dump(transformer, stage / transformer_name)
    joblib.dump(target, stage / target_name)
    write_json(stage / f"fold_{fold_id:02d}_history.json", {key: [float(x) for x in value] for key, value in history.history.items()})
    record = {
        "id": fold_id, "weights": weights, "preprocessor": transformer_name,
        "target": target_name, "input_shape": list(first.shape[1:]),
        "feature_names": transformer.feature_names_, "epochs_ran": cfg.epochs,
        "fit_scope": "outer_training_observations_only", "target_fit_scope": "outer_training_labels_only",
    }
    del model, dataset, values, transformer
    tf.keras.backend.clear_session()
    gc.collect()
    return record, predictions


def train_temporal(
    cfg: ExperimentConfig, input_dir: str | Path, target_dir: str | Path, stage: Path,
    *, weather_csv: str | Path | None = None, encoding: str = "utf-8-sig",
) -> dict[str, Any]:
    """Evaluate expanding dates, then optionally refit a deployment model.

    All fitting happens inside each outer training split. Temporal stacking has
    its own inner temporal selection. The final refit has no evaluation score.
    """
    if cfg.family == "deep":
        from .models.deep import require_tensorflow
        require_tensorflow()
    raw = iter_cases(input_dir, target_dir, training=True, encoding=encoding)
    weather = load_weather(weather_csv, cfg) if weather_csv else None
    samples = build_daily_samples(raw, cfg, weather)
    del raw
    eligible = np.asarray([i for i, s in enumerate(samples) if s.y is not None and s.row_index is not None], dtype=np.int64)
    if len(eligible) == 0:
        raise ValueError("No labeled daily samples remain")
    plan = CausalWindowPlan(samples, cfg.window_width)
    splits = expanding_date_splits(
        [samples[int(i)].target_time for i in eligible], cfg.temporal_folds,
        gap_days=cfg.gap_days, source_start=plan.source_start[eligible],
        source_end=plan.source_end[eligible], purge_overlapping_features=cfg.purge_overlap,
    )
    jobs = [(eligible[train], eligible[val], "evaluation") for train, val in splits]
    if cfg.refit_full:
        jobs.append((eligible, np.empty(0, dtype=np.int64), "deployment"))
    fold_records, fold_metrics, frames = [], [], []
    for fold_id, (train_rows, val_rows, role) in enumerate(jobs):
        if cfg.family == "deep":
            record, predicted = _fit_deep_fold(samples, plan, train_rows, val_rows, cfg, stage, fold_id)
        else:
            from .models.temporal_stacking import TemporalStackingEnsemble
            model = TemporalStackingEnsemble(cfg).fit([samples[int(i)] for i in train_rows])
            predicted = None
            if len(val_rows):
                end = max(samples[int(i)].target_time for i in val_rows)
                prefix_rows = [i for i, sample in enumerate(samples) if sample.target_time <= end]
                local = {original: index for index, original in enumerate(prefix_rows)}
                all_predictions = model.predict([samples[i] for i in prefix_rows])
                predicted = all_predictions[[local[int(i)] for i in val_rows]]
            model_name = f"fold_{fold_id:02d}_model.joblib"
            joblib.dump(model, stage / model_name)
            feature_names = list(getattr(model, "feature_names_", []))
            record = {"id": fold_id, "model_file": model_name, "feature_names": feature_names}
            write_json(stage / f"fold_{fold_id:02d}_selection.json", model.report_)
            del model
        record.update({
            "role": role, "n_train": len(train_rows),
            "train_label_start": min(samples[int(i)].target_time for i in train_rows).isoformat(),
            "train_label_end": max(samples[int(i)].target_time for i in train_rows).isoformat(),
            "train_source_end": str(pd.Timestamp(plan.source_end[train_rows].max())),
        })
        if len(val_rows):
            actual = np.asarray([samples[int(i)].y for i in val_rows], dtype=np.float64)
            metric = {
                "fold": fold_id, "n_train": len(train_rows), "n_validation": len(val_rows),
                "rmse_raw_rate": _rmse(actual, np.asarray(predicted)),
                "train_label_end": record["train_label_end"],
                "validation_label_start": min(samples[int(i)].target_time for i in val_rows).isoformat(),
                "validation_forecast_origin_min": str(pd.Timestamp(plan.source_end[val_rows].min())),
                "validation_source_start_min": str(pd.Timestamp(plan.source_start[val_rows].min())),
            }
            fold_metrics.append(metric)
            frames.append(pd.DataFrame({
                "case": [samples[int(i)].case_id for i in val_rows],
                "target_time": [samples[int(i)].target_time.isoformat() for i in val_rows],
                "fold": fold_id, "rate": actual, "prediction": predicted,
            }))
        fold_records.append(record)
    validation = pd.concat(frames, ignore_index=True)
    validation.to_csv(stage / "validation_predictions.csv", index=False, encoding="utf-8-sig")
    write_json(stage / "metrics.json", {
        "protocol": "expanding_global_dates", "folds": fold_metrics,
        "evaluated_rows": len(validation), "labeled_rows": len(eligible),
        "warmup_rows_without_evaluation": len(eligible) - len(validation),
        "rmse_raw_rate": _rmse(validation["rate"].to_numpy(), validation["prediction"].to_numpy()),
        "target_evaluation": "original validation labels, no clipping or interpolation",
        "outer_validation_used_for_model_selection": False,
        "epoch_selection": "fixed epochs; no outer-validation callbacks",
        "window_direction": "past", "gap_days": cfg.gap_days,
        "purge_overlapping_observations": cfg.purge_overlap,
        "deployment_refit": cfg.refit_full,
    })
    write_json(stage / "config.json", cfg.to_dict())
    return {
        "artifact_version": 2, "protocol": "temporal",
        "created_utc": datetime.now(timezone.utc).isoformat(), "config": cfg.to_dict(),
        "feature_names": fold_records[-1]["feature_names"], "folds": fold_records,
        "deployment_fold": fold_records[-1]["id"],
        "training_cases": list(dict.fromkeys(s.case_id for s in samples)),
        "training_rows": len(eligible), "window_direction": "past",
        "forecast_contract": "after the observation day closes; no target-day weather observations",
    }


def _folds(manifest: dict[str, Any], requested: list[int] | None, cfg: ExperimentConfig) -> list[dict[str, Any]]:
    folds = manifest.get("folds")
    if not isinstance(folds, list) or not folds or any(not isinstance(f, dict) or type(f.get("id")) is not int for f in folds):
        raise ValueError("Invalid temporal fold records")
    ids = [fold["id"] for fold in folds]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate saved fold IDs")
    deployment = manifest.get("deployment_fold")
    if requested is None and type(deployment) is not int:
        raise ValueError("Temporal artifact requires an integer deployment_fold")
    selection = requested if requested is not None else [deployment]
    if not set(selection) <= set(ids):
        raise ValueError(f"Choose saved fold IDs from {ids}")
    selected = [fold for fold in folds if fold["id"] in selection]
    required = ["train_label_end", "feature_names"] + (["preprocessor", "target", "weights", "input_shape"] if cfg.family == "deep" else ["model_file"])
    if any(any(key not in fold for key in required) for fold in selected):
        raise ValueError("Temporal fold is missing required model metadata")
    for fold in selected:
        features = fold["feature_names"]
        if (not isinstance(features, list) or not features
                or any(not isinstance(name, str) or not name for name in features)
                or len(features) != len(set(features))):
            raise ValueError("Invalid temporal fold feature schema")
        if not isinstance(fold["train_label_end"], str):
            raise ValueError("Temporal train_label_end must be a timestamp string")
        cutoff = pd.Timestamp(fold["train_label_end"])
        if pd.isna(cutoff) or cutoff.tzinfo is not None:
            raise ValueError("Temporal train_label_end must use a valid naive local timestamp")
        if cfg.family == "deep":
            expected = ([cfg.samples_per_day, len(features), cfg.window_width] if cfg.model == "textcnn2d"
                        else [cfg.samples_per_day, len(features) * cfg.window_width])
            if fold["input_shape"] != expected:
                raise ValueError("Temporal input shape disagrees with feature/window configuration")
    return selected


def predict_temporal(
    artifact_dir: str | Path, manifest: dict[str, Any], input_dir: str | Path,
    template_dir: str | Path, output_dir: str | Path, *,
    weather_csv: str | Path | None = None, fold_ids: list[int] | None = None,
    batch_size: int | None = None, encoding: str = "utf-8-sig",
    allow_historical_inference: bool = False,
) -> list[Path]:
    """Stream cases, form past-only batches, and average selected raw-rate outputs."""
    directory = Path(artifact_dir).expanduser()
    cfg = make_config(manifest["config"]["experiment"], manifest["config"])
    folds = _folds(manifest, fold_ids, cfg)
    file_keys = ("preprocessor", "target", "weights") if cfg.family == "deep" else ("model_file",)
    for fold in folds:
        for key in file_keys:
            artifact_file(directory, fold[key], manifest)
    cutoff = max(pd.Timestamp(fold["train_label_end"]) for fold in folds)
    if weather_csv is not None and cfg.experiment != "sliding_weather":
        raise ValueError("--weather-csv is only used by sliding_weather")
    weather = load_weather(weather_csv, cfg) if weather_csv else None
    predictions: dict[str, np.ndarray] = {}
    output_cases: list[PreparedCase] = []
    if allow_historical_inference:
        LOGGER.warning("Historical inference explicitly enabled; these outputs are not an independent future evaluation")
    for raw in iter_cases(input_dir, template_dir, training=False, encoding=encoding):
        samples = build_daily_samples([raw], cfg, weather)
        rows = np.asarray([i for i, sample in enumerate(samples) if sample.row_index is not None], dtype=np.int64)
        if not len(rows):
            raise ValueError(f"{raw.case_id}: no requested daily forecasts")
        origin = min(samples[int(i)].source_end for i in rows)
        if not allow_historical_inference and cutoff >= origin:
            raise ValueError(f"{raw.case_id}: forecast origin {origin} is not after trained-label cutoff {cutoff}; use a prior model, or explicitly --allow-historical-inference for a non-evaluation replay")
        result = np.zeros(len(raw.template), dtype=np.float64)
        for fold in folds:
            if cfg.family == "deep":
                from .models.deep import build_model, require_tensorflow
                tf = require_tensorflow()
                tf.keras.backend.clear_session()
                transformer = joblib.load(artifact_file(directory, fold["preprocessor"], manifest))
                target = joblib.load(artifact_file(directory, fold["target"], manifest))
                if transformer.config.to_dict() != cfg.to_dict() or transformer.feature_names_ != fold["feature_names"]:
                    raise ValueError("Saved temporal preprocessing state does not match configuration/schema")
                if (target.kind, target.iqr_weight, target.clip) != (cfg.target_transform, cfg.target_iqr, cfg.target_clip):
                    raise ValueError("Saved target transform does not match configuration")
                enforce_tensor_budget((len(samples), cfg.samples_per_day, len(transformer.feature_names_)), cfg, batch_size=batch_size or cfg.batch_size)
                values = transformer.transform(samples)
                plan = CausalWindowPlan(samples, cfg.window_width)
                model = build_model(cfg.model, tuple(fold["input_shape"]))
                model.load_weights(str(artifact_file(directory, fold["weights"], manifest)))
                predicted = target.inverse(predict_batches(model, values, plan, rows, cfg, batch_size or cfg.batch_size))
                del model, values, transformer
                tf.keras.backend.clear_session()
                gc.collect()
            else:
                model = joblib.load(artifact_file(directory, fold["model_file"], manifest))
                if model.config.to_dict() != cfg.to_dict():
                    raise ValueError("Saved temporal stacking settings do not match configuration")
                predicted = np.asarray(model.predict(samples), dtype=np.float64)[rows]
                del model
            if predicted.shape != (len(rows),) or not np.isfinite(predicted).all():
                raise ValueError("Misaligned or nonfinite temporal predictions")
            for index, sample_row in enumerate(rows):
                result[samples[int(sample_row)].row_index] += predicted[index] / len(folds)
        predictions[raw.case_id] = result
        output_cases.append(PreparedCase(raw.case_id, np.empty((0, 0)), None, raw.template.copy()))
        del samples, raw
    return write_submissions(output_cases, predictions, output_dir, decimals=None)
