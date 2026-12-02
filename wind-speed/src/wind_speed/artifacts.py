"""Versioned fold-local models, inference, and atomic model persistence."""

from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
import platform
import pickle
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.utils.validation import check_is_fitted

from .config import FEATURE_COLUMNS, MODEL_NAMES, TrainConfig
from .io import atomic_write, normalized_path
from .models import FoldPredictor
from .preprocessing import FoldPreprocessor, inverse_target, require_columns
from .splits import validate_future_input

FORMAT_NAME = "wind-speed-stacking-v2"


def runtime_versions() -> dict[str, str]:
    """Capture libraries controlling estimator behavior and persistence."""
    return {"python": platform.python_version(), **{
        package: version(package) for package in ("numpy", "pandas", "scikit-learn", "joblib")
    }}


@dataclass
class StackingArtifact:
    """Selected fold estimators with individual encoders/scalers and a meta model."""

    base_models: dict[str, list[FoldPredictor]]
    meta_model: LinearRegression
    metadata: dict[str, object]
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS

    def predict(self, frame: pd.DataFrame, batch_size: int | None = None) -> np.ndarray:
        """Predict in input order, streaming fold means within bounded batches."""
        if batch_size is not None and (type(batch_size) is not int or batch_size <= 0):
            raise ValueError("batch_size must be a positive integer or None.")
        require_columns(frame, FEATURE_COLUMNS)
        validate_future_input(frame, self.metadata)
        batch_size = batch_size or self.metadata["config"].get("predict_batch_size") or len(frame)
        prediction = np.empty(len(frame), dtype=float)
        for start in range(0, len(frame), batch_size):
            batch = frame.iloc[start:start + batch_size]
            meta_features = np.zeros((len(batch), len(self.base_models)), dtype=float)
            for column, models in enumerate(self.base_models.values()):
                for fold in models:
                    meta_features[:, column] += fold.predict_log(batch)
                meta_features[:, column] /= len(models)
            prediction[start:start + len(batch)] = inverse_target(self.meta_model.predict(meta_features))
        return prediction

    def validate(self) -> None:
        """Convert malformed model structures to one readable validation error."""
        try:
            self._validate_state()
        except (ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
            raise ValueError(f"Invalid model artifact: {exc}") from exc

    def _validate_state(self) -> None:
        """Verify saved protocol, fitted state, feature schema, fold counts, and order."""
        if tuple(self.feature_columns) != FEATURE_COLUMNS or not isinstance(self.metadata, dict):
            raise ValueError("Invalid artifact feature schema or metadata.")
        try:
            config = TrainConfig(**self.metadata["config"])
            config.validate()
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid or missing artifact training configuration.") from exc
        if not isinstance(self.base_models, dict) or not self.base_models:
            raise ValueError("Artifact has no base models.")
        if list(self.base_models) != [name for name in MODEL_NAMES if name in self.base_models]:
            raise ValueError("Artifact base-model names/order are invalid.")
        if len(self.base_models) != config.best_n:
            raise ValueError("Artifact base-model count does not match best_n.")
        if self.metadata.get("selected_model_names") != list(self.base_models):
            raise ValueError("Artifact selection metadata and actual models disagree.")
        estimator_classes = {"bagging": BaggingRegressor, "extra_trees": ExtraTreesRegressor, "random_forest": RandomForestRegressor}
        expected_scaler = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}[config.scaler]
        if config.protocol == "notebook" and config.scaler == "robust":
            expected_scaler = MinMaxScaler
        for name, folds in self.base_models.items():
            if not isinstance(folds, list) or len(folds) != config.cv:
                raise ValueError("Artifact fold count does not match cv.")
            for fold in folds:
                if not isinstance(fold, FoldPredictor):
                    raise ValueError("Artifact contains an invalid fold predictor.")
                if not isinstance(fold.estimator, estimator_classes[name]):
                    raise ValueError("A fold regressor type does not match its model name.")
                if not isinstance(fold.preprocessor, FoldPreprocessor):
                    raise ValueError("A fold preprocessor has an invalid type.")
                if not isinstance(fold.preprocessor.scaler, expected_scaler):
                    raise ValueError("A fold scaler type does not match the training configuration.")
                expected_encoder = OrdinalEncoder if config.protocol == "safe" else LabelEncoder
                if not isinstance(fold.preprocessor.encoder, expected_encoder):
                    raise ValueError("A fold encoder type does not match the training protocol.")
                check_is_fitted(fold.estimator)
                check_is_fitted(fold.preprocessor.encoder)
                check_is_fitted(fold.preprocessor.scaler)
                if getattr(fold.estimator, "n_features_in_", None) != len(FEATURE_COLUMNS):
                    raise ValueError("A fold regressor has an incompatible feature count.")
                if getattr(fold.preprocessor.scaler, "n_features_in_", None) != len(FEATURE_COLUMNS):
                    raise ValueError("A fold scaler has an incompatible feature count.")
                if type(fold.preprocessor.fit_row_count) is not int or fold.preprocessor.fit_row_count <= 0:
                    raise ValueError("A fold preprocessor fit row count is invalid.")
                vectors = ["scale_"]
                vectors += ["mean_", "var_"] if isinstance(fold.preprocessor.scaler, StandardScaler) else []
                vectors += ["center_"] if isinstance(fold.preprocessor.scaler, RobustScaler) else []
                vectors += ["min_", "data_min_", "data_max_"] if isinstance(fold.preprocessor.scaler, MinMaxScaler) else []
                for field in vectors:
                    values = np.asarray(getattr(fold.preprocessor.scaler, field))
                    if values.shape != (len(FEATURE_COLUMNS),) or not np.isfinite(values).all():
                        raise ValueError(f"A fold scaler's {field} state is invalid.")
                if config.protocol == "safe":
                    encoder = fold.preprocessor.encoder
                    if encoder.n_features_in_ != 1 or len(encoder.categories_) != 1 or len(encoder.categories_[0]) == 0:
                        raise ValueError("A fold encoder has an incompatible category schema.")
                    if encoder.handle_unknown != "use_encoded_value" or encoder.unknown_value != -1:
                        raise ValueError("A fold encoder's unknown-category policy is inconsistent.")
                elif np.asarray(fold.preprocessor.encoder.classes_).ndim != 1 or len(fold.preprocessor.encoder.classes_) == 0:
                    raise ValueError("A notebook encoder has an invalid category schema.")
                if fold.preprocessor.protocol != config.protocol:
                    raise ValueError("A fold preprocessor has an inconsistent protocol.")
        if not isinstance(self.meta_model, LinearRegression):
            raise ValueError("Artifact meta model must be LinearRegression.")
        check_is_fitted(self.meta_model)
        if self.meta_model.n_features_in_ != len(self.base_models):
            raise ValueError("The meta model does not match the selected base-model count.")
        if np.asarray(self.meta_model.coef_).shape != (len(self.base_models),) or not np.isfinite(self.meta_model.coef_).all() or not np.isfinite(self.meta_model.intercept_):
            raise ValueError("The meta model's fitted coefficients are invalid.")
        if not isinstance(self.metadata.get("versions"), dict):
            raise ValueError("Artifact runtime versions are missing.")
        if config.split == "time":
            audit = self.metadata.get("split_audit", {})
            if audit.get("strategy") != "time" or audit.get("time_column") != config.time_column:
                raise ValueError("Artifact temporal metadata is inconsistent.")
            try:
                cutoff = pd.Timestamp(audit["training_cutoff"])
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError("Artifact training cutoff is missing or invalid.") from exc
            if pd.isna(cutoff) or cutoff.tzinfo is None:
                raise ValueError("Artifact training cutoff must be timezone-aware.")


def save_artifact(artifact: StackingArtifact, path: str | Path, *, overwrite: bool = False) -> None:
    """Atomically save the complete validated v2 inference state."""
    artifact.validate()
    atomic_write(path, lambda temporary: joblib.dump({"format": FORMAT_NAME, "artifact": artifact}, temporary, compress=3), overwrite=overwrite)


def load_artifact(path: str | Path, *, allow_version_mismatch: bool = False) -> StackingArtifact:
    """Load trusted v2 joblib data and reject incompatible runtime versions by default."""
    source = normalized_path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Model file not found: {source}")
    try:
        payload = joblib.load(source)
    except (EOFError, ValueError, TypeError, ImportError, AttributeError, IndexError, KeyError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Cannot read model artifact {source}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != FORMAT_NAME:
        raise ValueError(f"Unsupported artifact format; expected {FORMAT_NAME}. Retrain v1 models with this version.")
    artifact = payload.get("artifact")
    if not isinstance(artifact, StackingArtifact):
        raise ValueError("Artifact file does not contain StackingArtifact.")
    artifact.validate()
    saved = artifact.metadata["versions"]
    current = runtime_versions()
    mismatches = {name: {"saved": saved.get(name), "current": current[name]} for name in current if saved.get(name) != current[name]}
    if mismatches:
        message = f"Artifact runtime version mismatch: {mismatches}. Use the saved environment for reproducibility."
        if not allow_version_mismatch:
            raise ValueError(message + " Override only explicitly with --allow-version-mismatch.")
        warnings.warn(message, UserWarning, stacklevel=2)
    return artifact
