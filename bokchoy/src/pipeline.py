"""Train persisted experiment artifacts and run standalone inference."""

from __future__ import annotations

from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any
import gc
import json
import logging
import platform
import random
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .config import ExperimentConfig, make_config
from .data import PreparedCase, load_cases, write_submissions
from .preprocessing import SensorPreprocessor, TensorScaler, load_weather
from .targets import TargetTransform
from .windows import make_windows

LOGGER = logging.getLogger(__name__)
ARTIFACT_VERSION = 2


def _clear_deep_backend() -> None:
    """Release backend state after successful or failed public deep operations."""
    tf = sys.modules.get("tensorflow")
    if tf is not None:
        try:
            tf.keras.backend.clear_session()
        except (AttributeError, RuntimeError):
            LOGGER.debug("Backend cleanup unavailable during runtime failure", exc_info=True)
    gc.collect()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _new_directory(path: str | Path) -> Path:
    directory = Path(path).expanduser()
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"Choose a new or empty output directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "scikit-learn", "joblib", "tensorflow", "tensorflow-cpu",
                 "xgboost", "lightgbm", "catboost"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return versions


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate actual RMSE without version-dependent squared=False arguments."""
    actual, predicted = np.asarray(y_true).reshape(-1), np.asarray(y_pred).reshape(-1)
    if actual.shape != predicted.shape or not actual.size:
        raise ValueError("RMSE needs equally sized nonempty arrays")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("RMSE inputs must be finite")
    return float(np.sqrt(np.mean((actual.astype(np.float64) - predicted) ** 2)))


def _targets(cases: list[PreparedCase]) -> np.ndarray:
    if any(c.y is None for c in cases):
        raise ValueError("Training labels are missing")
    return np.concatenate([np.asarray(c.y).reshape(-1) for c in cases])


def _input_windows(arrays: list[np.ndarray], cfg: ExperimentConfig, *, training: bool) -> np.ndarray:
    """Build source-layout windows under an explicit boundary policy."""
    if not arrays:
        raise ValueError("At least one case tensor is required")
    kwargs = dict(width=cfg.window_width, layout=cfg.window_layout, output_2d=cfg.model == "textcnn2d")
    if len(arrays) == 1:
        return make_windows(arrays[0], **kwargs)
    if training and cfg.window_scope == "fold":
        return make_windows(np.concatenate(arrays, axis=0), **kwargs)
    first = make_windows(arrays[0], **kwargs)
    output = np.empty((sum(len(a) for a in arrays), *first.shape[1:]), dtype=first.dtype)
    output[:len(first)] = first
    offset = len(first)
    del first
    for array in arrays[1:]:
        current = make_windows(array, **kwargs)
        if current.shape[1:] != output.shape[1:]:
            raise ValueError("Case window shapes do not match")
        output[offset:offset + len(current)] = current
        offset += len(current)
        del current
    return output


def _case_splits(cases: list[PreparedCase], count: int) -> list[tuple[list[PreparedCase], list[PreparedCase]]]:
    if len(cases) <= count:
        raise ValueError(f"Need more than validation_cases={count} training cases; got {len(cases)}")
    return [
        (cases[:start] + cases[start + count:], cases[start:start + count])
        for start in range(0, len(cases), count)
    ]


def _fit_deep(
    cases: list[PreparedCase], cfg: ExperimentConfig, target: TargetTransform, destination: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from .models.deep import build_model, compile_model, require_tensorflow, set_tf_seed

    tf = require_tensorflow()
    common_scaler = None
    if cfg.scaling_scope == "train":
        common_scaler = TensorScaler(cfg.scaler).fit([c.X for c in cases])
    case_splits = _case_splits(cases, cfg.validation_cases) if cfg.cv_mode == "case" else None
    all_X = np.concatenate([c.X for c in cases]) if cfg.cv_mode == "kfold" else None
    all_y = _targets(cases)
    row_case = np.concatenate([np.repeat(c.case_id, len(c.X)) for c in cases])
    row_time = np.concatenate([c.template["시간"].astype(str).to_numpy() for c in cases])
    if cfg.cv_mode == "kfold":
        if len(all_y) < cfg.folds:
            raise ValueError(f"Need at least {cfg.folds} samples for KFold")
        split_indices = list(KFold(n_splits=cfg.folds, shuffle=False).split(all_X))
    else:
        split_indices = [None] * len(case_splits)
    fold_records: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    validation_frames = []
    for fold_id, indices in enumerate(split_indices):
        tf.keras.backend.clear_session()
        set_tf_seed((cfg.seed + fold_id) % (2**32), cfg.deterministic)
        if case_splits is not None:
            train_cases, val_cases = case_splits[fold_id]
            train_arrays, val_arrays = [c.X for c in train_cases], [c.X for c in val_cases]
            train_y_raw, val_y_raw = _targets(train_cases), _targets(val_cases)
            val_ids = np.concatenate([np.repeat(c.case_id, len(c.X)) for c in val_cases])
            val_times = np.concatenate([c.template["시간"].astype(str).to_numpy() for c in val_cases])
            val_case_ids = [c.case_id for c in val_cases]
        else:
            train_index, val_index = indices
            train_arrays, val_arrays = [all_X[train_index]], [all_X[val_index]]
            train_y_raw, val_y_raw = all_y[train_index], all_y[val_index]
            val_ids, val_times = row_case[val_index], row_time[val_index]
            val_case_ids = sorted(set(val_ids.tolist()))
        scaler = common_scaler or TensorScaler(cfg.scaler).fit(train_arrays)
        X_train = _input_windows([scaler.transform(a) for a in train_arrays], cfg, training=True)
        X_val = _input_windows([scaler.transform(a) for a in val_arrays], cfg, training=True)
        y_train = target.transform(train_y_raw).astype(np.float32).reshape(-1, 1)
        y_val = target.transform(val_y_raw).astype(np.float32).reshape(-1, 1)
        if len(X_train) != len(y_train) or len(X_val) != len(y_val):
            raise ValueError("Window output and target sample counts do not match")
        model = build_model(cfg.model, tuple(X_train.shape[1:]))
        compile_model(model, cfg.learning_rate, cfg.decay_steps)
        train_ds = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
                    .shuffle(len(X_train), seed=(cfg.seed + fold_id) % (2**32), reshuffle_each_iteration=True)
                    .batch(cfg.batch_size).prefetch(tf.data.AUTOTUNE))
        val_ds = (tf.data.Dataset.from_tensor_slices((X_val, y_val))
                  .batch(cfg.batch_size).prefetch(tf.data.AUTOTUNE))
        weights_name, scaler_name = f"fold_{fold_id:02d}.weights.h5", f"fold_{fold_id:02d}_scaler.joblib"
        weights_path = destination / weights_name
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.patience, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(str(weights_path), monitor="val_loss", save_best_only=True, save_weights_only=True),
            tf.keras.callbacks.TerminateOnNaN(),
        ]
        LOGGER.info("Training fold %s/%s, inputs=%s, validation=%s", fold_id + 1, len(split_indices), X_train.shape, X_val.shape)
        history = model.fit(train_ds, validation_data=val_ds, epochs=cfg.epochs, callbacks=callbacks, verbose=2)
        if not weights_path.is_file():
            raise RuntimeError(f"Fold {fold_id}: no finite validation checkpoint was saved")
        model.load_weights(str(weights_path))
        predicted = model.predict(val_ds, verbose=0).reshape(-1)
        rate_prediction = target.inverse(predicted)
        fold_metric = {
            "fold": fold_id,
            "validation_cases": val_case_ids,
            "n_train": len(y_train), "n_validation": len(y_val),
            "rmse_training_scale": rmse(y_val, predicted),
            "rmse_rate": rmse(val_y_raw, rate_prediction),
            "epochs_ran": len(history.history["loss"]),
        }
        metrics.append(fold_metric)
        validation_frames.append(pd.DataFrame({
            "case": val_ids, "시간": val_times, "fold": fold_id,
            "rate": val_y_raw, "prediction": rate_prediction,
        }))
        joblib.dump(scaler, destination / scaler_name)
        _write_json(destination / f"fold_{fold_id:02d}_history.json", {
            key: [float(v) if np.isfinite(v) else None for v in values]
            for key, values in history.history.items()
        })
        fold_records.append({"id": fold_id, "weights": weights_name, "scaler": scaler_name,
                             "input_shape": list(X_train.shape[1:])})
        del model, train_ds, val_ds, X_train, X_val, train_arrays, val_arrays
        tf.keras.backend.clear_session()
        gc.collect()
    validation = pd.concat(validation_frames, ignore_index=True)
    validation.to_csv(destination / "validation_predictions.csv", index=False, encoding="utf-8-sig")
    report = {
        "folds": metrics,
        "oof_rmse_rate": rmse(validation["rate"].to_numpy(), validation["prediction"].to_numpy()),
        "mean_fold_rmse_rate": float(np.mean([f["rmse_rate"] for f in metrics])),
        "scaling_scope": cfg.scaling_scope,
        "target_fit_scope": "all_training_rows",
        "window_scope": cfg.window_scope,
    }
    return fold_records, report


def _case_vectors(cases: list[PreparedCase], *, drop_top: int = 0) -> np.ndarray:
    """Reproduce knn's global largest-rate exclusion before case means."""
    keep = np.ones(sum(len(c.X) for c in cases), dtype=bool)
    if drop_top:
        labels = _targets(cases)
        if drop_top >= len(labels):
            raise ValueError("neighbor_drop_top removes every training observation")
        keep[np.argsort(-labels, kind="stable")[:drop_top]] = False
    vectors, start = [], 0
    for case in cases:
        selected = case.X[keep[start:start + len(case.X)]]
        if not len(selected):
            raise ValueError(f"Largest-rate exclusion removes every row of {case.case_id}; reduce neighbor_drop_top")
        vectors.append(selected.mean(axis=0))
        start += len(case.X)
    return np.asarray(vectors, dtype=np.float32)


def _train_legacy(
    config: ExperimentConfig,
    input_dir: str | Path,
    target_dir: str | Path,
    output_dir: str | Path,
    *,
    weather_csv: str | Path | None = None,
    encoding: str = "utf-8-sig",
) -> dict[str, Any]:
    """Train all required models and save one self-describing artifact directory.

    Args:
        config: Validated source experiment settings.
        input_dir: Training sensor CSVs.
        target_dir: Training daily rate CSVs.
        output_dir: New or empty artifact directory.
        weather_csv: Required external weather file for sliding_weather.
        encoding: Sensor and label CSV encoding.

    Returns:
        JSON-compatible manifest. It is written only after all training succeeds.
    """
    config.validate()
    if config.family == "deep":
        from .models.deep import require_tensorflow
        require_tensorflow()
    random.seed(config.seed)
    np.random.seed(config.seed)
    destination = _new_directory(output_dir)
    raw = load_cases(input_dir, target_dir, training=True, encoding=encoding)
    weather = load_weather(weather_csv, config) if weather_csv is not None else None
    preprocessor = SensorPreprocessor(config)
    cases = preprocessor.fit_transform(raw, weather)
    del raw
    target = TargetTransform(config.target_transform, config.target_iqr, config.target_clip).fit(_targets(cases))
    joblib.dump(preprocessor, destination / "preprocessor.joblib")
    joblib.dump(target, destination / "target.joblib")
    _write_json(destination / "config.json", config.to_dict())
    manifest: dict[str, Any] = {
        "artifact_version": ARTIFACT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config.to_dict(),
        "feature_names": preprocessor.feature_names_,
        "training_cases": [c.case_id for c in cases],
        "training_rows": sum(len(c.X) for c in cases),
        "versions": _versions(),
        "preprocessor": "preprocessor.joblib", "target": "target.joblib",
    }
    if config.family == "deep":
        manifest["folds"], report = _fit_deep(cases, config, target, destination)
    elif config.family == "stacking":
        from .models.stacking import StackingEnsemble
        model = StackingEnsemble(
            model_names=config.model_names, n_splits=config.folds, best_n=config.best_n,
            meta_mode="mean" if config.experiment == "flow_stacking" else "concat",
            select_best_count=config.experiment == "flow_stacking", scaler=config.scaler,
            seed=config.seed, n_jobs=config.n_jobs, scaling_scope=config.scaling_scope,
        )
        model.fit(np.concatenate([c.X for c in cases]), target.transform(_targets(cases)))
        joblib.dump(model, destination / "model.joblib")
        manifest["model_file"], report = "model.joblib", model.report_
    else:
        from .neighbors import CaseNeighborIndex
        model = CaseNeighborIndex(config.scaler, config.neighbor_k)
        model.fit(_case_vectors(cases, drop_top=config.neighbor_drop_top), [c.case_id for c in cases])
        joblib.dump(model, destination / "neighbors.joblib")
        manifest["model_file"] = "neighbors.joblib"
        report = {"n_cases": len(cases), "metric": "unnormalized inner product", "predicts_growth_rate": False}
    _write_json(destination / "metrics.json", report)
    _write_json(destination / "manifest.json", manifest)
    LOGGER.info("Saved %s artifact to %s", config.experiment, destination)
    return manifest


def _artifact_file(directory: Path, name: str, manifest: dict[str, Any] | None = None) -> Path:
    """Resolve a regular member, optionally requiring checksum-index membership."""
    from .artifacts import artifact_file
    return artifact_file(directory, name, manifest)


def _predict_legacy(
    artifact_dir: str | Path,
    input_dir: str | Path,
    template_dir: str | Path,
    output_dir: str | Path,
    *,
    weather_csv: str | Path | None = None,
    fold_ids: list[int] | None = None,
    batch_size: int | None = None,
    encoding: str = "utf-8-sig",
) -> list[Path]:
    """Stream legacy test cases after the public wrapper verifies all hashes.

    Keep only output templates and prediction vectors across cases. Tabular
    models are loaded once. Deep weights are loaded per case/fold, bounding
    accelerator memory at one model at the cost of additional weight reads.
    Fold predictions are inverse-transformed before averaging in rate units.
    """
    from .artifacts import atomic_directory
    from .data import iter_cases

    directory = Path(artifact_dir).expanduser()
    try:
        manifest = json.loads(_artifact_file(directory, "manifest.json").read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot parse artifact manifest: {exc}") from exc
    if not isinstance(manifest, dict) or type(manifest.get("artifact_version")) is not int or manifest["artifact_version"] != ARTIFACT_VERSION:
        raise ValueError("Unsupported or missing artifact_version")
    values = manifest.get("config")
    if not isinstance(values, dict) or not isinstance(values.get("experiment"), str):
        raise ValueError("Legacy artifact requires a config object with an experiment name")
    cfg = make_config(values["experiment"], values)
    if cfg.protocol != "legacy":
        raise ValueError("Legacy inference requires a legacy artifact configuration")
    feature_names = manifest.get("feature_names")
    if (not isinstance(feature_names, list) or not feature_names
            or any(not isinstance(name, str) or not name for name in feature_names)
            or len(set(feature_names)) != len(feature_names)):
        raise ValueError("Artifact feature_names must contain unique nonempty strings")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch_size must be a positive integer")
    if fold_ids is not None and (
        not isinstance(fold_ids, list) or not fold_ids
        or any(type(value) is not int or value < 0 for value in fold_ids)
        or len(set(fold_ids)) != len(fold_ids)
    ):
        raise ValueError("fold_ids must contain unique nonnegative integers")
    if fold_ids is not None and cfg.family != "deep":
        raise ValueError("--folds selection applies only to deep artifacts")
    if weather_csv is not None and cfg.experiment != "sliding_weather":
        raise ValueError("--weather-csv is only used by sliding_weather")
    if cfg.experiment == "sliding_weather" and weather_csv is None:
        raise ValueError("sliding_weather requires --weather-csv")

    def member(owner: dict[str, Any], key: str) -> Path:
        name = owner.get(key)
        if not isinstance(name, str) or not name:
            raise ValueError(f"Artifact requires a filename field {key!r}")
        return _artifact_file(directory, name, manifest)

    # Validate all model references before the first Python object is loaded.
    preprocessor_path, target_path = member(manifest, "preprocessor"), member(manifest, "target")
    folds: list[dict[str, Any]] = []
    model_path = None
    if cfg.family == "deep":
        records = manifest.get("folds")
        if not isinstance(records, list) or not records:
            raise ValueError("Deep artifact requires a nonempty fold list")
        available_ids = []
        expected_shape = ([cfg.samples_per_day, len(feature_names), cfg.window_width]
                          if cfg.model == "textcnn2d"
                          else [cfg.samples_per_day, len(feature_names) * cfg.window_width])
        for record in records:
            if not isinstance(record, dict) or type(record.get("id")) is not int or record["id"] < 0:
                raise ValueError("Each artifact fold requires a nonnegative integer id")
            shape = record.get("input_shape")
            if (not isinstance(shape, list) or any(type(dimension) is not int or dimension < 1 for dimension in shape)
                    or shape != expected_shape):
                raise ValueError("Artifact fold input_shape disagrees with the saved feature schema")
            member(record, "weights")
            member(record, "scaler")
            available_ids.append(record["id"])
        if len(set(available_ids)) != len(available_ids):
            raise ValueError("Artifact fold IDs must be unique")
        if fold_ids is not None and not set(fold_ids) <= set(available_ids):
            raise ValueError(f"Choose fold IDs from {available_ids}")
        folds = [record for record in records if fold_ids is None or record["id"] in fold_ids]
    else:
        model_path = member(manifest, "model_file")

    preprocessor = joblib.load(preprocessor_path)
    target = joblib.load(target_path)
    if not isinstance(preprocessor, SensorPreprocessor) or not isinstance(getattr(preprocessor, "config", None), ExperimentConfig):
        raise ValueError("Artifact preprocessor has an unexpected object type")
    if not isinstance(target, TargetTransform) or not getattr(target, "fitted_", False):
        raise ValueError("Artifact target transform is not a fitted TargetTransform")
    if preprocessor.config.to_dict() != cfg.to_dict() or getattr(preprocessor, "feature_names_", None) != feature_names:
        raise ValueError("Manifest and saved preprocessing configuration do not match")
    if (target.kind, target.iqr_weight, target.clip) != (cfg.target_transform, cfg.target_iqr, cfg.target_clip):
        raise ValueError("Manifest and saved target transform do not match")
    weather = load_weather(weather_csv, cfg) if weather_csv is not None else None
    model = None
    if cfg.family != "deep":
        model = joblib.load(model_path)
        method = "query" if cfg.family == "neighbors" else "predict"
        if not callable(getattr(model, method, None)):
            raise ValueError(f"Artifact model has no callable {method} method")
    else:
        from .models.deep import build_model, require_tensorflow
        tf = require_tensorflow()

    def rate_vector(raw_prediction: Any, count: int, case_id: str) -> np.ndarray:
        values = np.asarray(raw_prediction)
        if (not (values.ndim == 1 or (values.ndim == 2 and values.shape[1] == 1))
                or len(values) != count or np.iscomplexobj(values)):
            raise ValueError(f"{case_id}: model must return one prediction per template row")
        try:
            values = values.astype(np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{case_id}: model predictions must be finite real numbers") from exc
        if not np.isfinite(values).all():
            raise ValueError(f"{case_id}: model predictions are not finite")
        return target.inverse(values)

    output_cases: list[PreparedCase] = []
    predictions: dict[str, np.ndarray] = {}
    neighbors = []
    for raw_case in iter_cases(input_dir, template_dir, training=False, encoding=encoding):
        case = preprocessor.transform([raw_case], weather)[0]
        del raw_case
        if cfg.family == "neighbors":
            neighbors.append(model.query(_case_vectors([case]), [case.case_id]))
        elif cfg.family == "stacking":
            predictions[case.case_id] = rate_vector(model.predict(case.X), len(case.template), case.case_id)
        else:
            averaged = np.zeros(len(case.template), dtype=np.float64)
            for fold in folds:
                tf.keras.backend.clear_session()
                model = None
                X = None
                try:
                    scaler = joblib.load(member(fold, "scaler"))
                    if (not isinstance(scaler, TensorScaler) or scaler.n_features_ != len(feature_names)
                            or scaler.method != cfg.scaler):
                        raise ValueError("Artifact fold scaler disagrees with the saved feature schema")
                    X = _input_windows([scaler.transform(case.X)], cfg, training=False)
                    if list(X.shape[1:]) != fold["input_shape"]:
                        raise ValueError(f"{case.case_id}: model input shape differs from artifact")
                    model = build_model(cfg.model, tuple(fold["input_shape"]))
                    model.load_weights(str(member(fold, "weights")))
                    raw_prediction = model.predict(X, batch_size=batch_size or cfg.batch_size, verbose=0)
                    with np.errstate(over="raise", invalid="raise"):
                        averaged += rate_vector(raw_prediction, len(case.template), case.case_id) / len(folds)
                    del raw_prediction
                finally:
                    del model, X
                    tf.keras.backend.clear_session()
                    gc.collect()
            if not np.isfinite(averaged).all():
                raise ValueError(f"{case.case_id}: fold mean is not finite")
            predictions[case.case_id] = averaged
        if cfg.family != "neighbors":
            # Submission writing needs only the template, never the sensor tensor.
            output_cases.append(PreparedCase(case.case_id, np.empty((0, 0)), None, case.template))
        del case
    if cfg.family == "neighbors":
        if not neighbors:
            raise ValueError("No inference cases were produced")
        destination = Path(output_dir).expanduser()
        with atomic_directory(destination) as stage:
            pd.concat(neighbors, ignore_index=True).to_csv(stage / "neighbors.csv", index=False, encoding="utf-8-sig")
        return [destination / "neighbors.csv"]
    decimals = 6 if cfg.experiment in {"baseline", "tutorial"} else None
    return write_submissions(output_cases, predictions, output_dir, decimals=decimals)


def train(
    config: ExperimentConfig,
    input_dir: str | Path,
    target_dir: str | Path,
    output_dir: str | Path,
    *,
    weather_csv: str | Path | None = None,
    encoding: str = "utf-8-sig",
) -> dict[str, Any]:
    """Fit an experiment and publish a complete, checksummed run atomically.

    Temporal is the default v2 protocol. Legacy explicitly preserves notebook
    evaluation rules and must not be interpreted as a chronological estimate.
    """
    from .artifacts import (
        atomic_directory, fingerprint_code, fingerprint_inputs,
        runtime_metadata, seal_artifact,
    )

    config.validate()
    if weather_csv is not None and config.experiment != "sliding_weather":
        raise ValueError("--weather-csv is only used by sliding_weather")
    if config.experiment == "sliding_weather" and weather_csv is None:
        raise ValueError("sliding_weather requires --weather-csv")
    before = fingerprint_inputs(input_dir, target_dir, weather_csv)
    code = fingerprint_code(Path(__file__).resolve().parents[1])
    with atomic_directory(output_dir) as stage:
        try:
            if config.protocol == "temporal":
                from .temporal_pipeline import train_temporal
                manifest = train_temporal(config, input_dir, target_dir, stage, weather_csv=weather_csv, encoding=encoding)
            else:
                manifest = _train_legacy(config, input_dir, target_dir, stage, weather_csv=weather_csv, encoding=encoding)
        finally:
            if config.family == "deep":
                _clear_deep_backend()
        after = fingerprint_inputs(input_dir, target_dir, weather_csv)
        if before != after or code != fingerprint_code(Path(__file__).resolve().parents[1]):
            raise ValueError("Training inputs or source code changed during the run; refusing to publish a mixed artifact")
        manifest["input_files"] = before
        manifest["source_files"] = code
        manifest["runtime"] = runtime_metadata()
        manifest["protocol"] = config.protocol
        manifest["artifact_version"] = ARTIFACT_VERSION
        manifest = seal_artifact(stage, manifest)
    return manifest


def predict(
    artifact_dir: str | Path,
    input_dir: str | Path,
    template_dir: str | Path,
    output_dir: str | Path,
    *,
    weather_csv: str | Path | None = None,
    fold_ids: list[int] | None = None,
    batch_size: int | None = None,
    encoding: str = "utf-8-sig",
    allow_historical_inference: bool = False,
) -> list[Path]:
    """Verify all persisted members before deserialization and run inference.

    Digest verification detects corruption or mixed runs. It does not make
    untrusted pickle/joblib content safe; use artifacts produced by this code.
    """
    from .artifacts import verify_artifact

    if type(allow_historical_inference) is not bool:
        raise ValueError("allow_historical_inference must be a boolean")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch_size must be a positive integer")
    if fold_ids is not None and (
        not isinstance(fold_ids, list) or not fold_ids
        or any(type(value) is not int or value < 0 for value in fold_ids)
        or len(set(fold_ids)) != len(fold_ids)
    ):
        raise ValueError("fold_ids must contain unique nonnegative integers")
    destination = Path(output_dir).expanduser()
    if destination.is_symlink() or (destination.exists() and (not destination.is_dir() or any(destination.iterdir()))):
        raise FileExistsError(f"Choose a new or empty output directory: {destination}")
    manifest = verify_artifact(Path(artifact_dir).expanduser(), expected_version=ARTIFACT_VERSION)
    cfg = make_config(manifest["config"].get("experiment", "dl"), manifest["config"])
    if manifest.get("protocol") != cfg.protocol:
        raise ValueError("Artifact protocol disagrees with its configuration")
    try:
        if cfg.protocol == "temporal":
            from .temporal_pipeline import predict_temporal
            return predict_temporal(
                artifact_dir, manifest, input_dir, template_dir, output_dir,
                weather_csv=weather_csv, fold_ids=fold_ids, batch_size=batch_size,
                encoding=encoding, allow_historical_inference=allow_historical_inference,
            )
        return _predict_legacy(artifact_dir, input_dir, template_dir, output_dir,
                               weather_csv=weather_csv, fold_ids=fold_ids, batch_size=batch_size, encoding=encoding)
    finally:
        if cfg.family == "deep":
            _clear_deep_backend()
