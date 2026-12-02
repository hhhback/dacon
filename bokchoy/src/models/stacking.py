"""Reusable OOF stacking from ``01_tutorial`` and ``flow_stacking``.

``meta_mode='concat'`` keeps one OOF feature per base model, as in the
tutorial. ``meta_mode='mean'`` averages base predictions into one feature
before fitting LinearRegression, as in flow_stacking. The model-selection
holdout uses fold-averaged predictions; the notebooks accidentally ranked
only the last fitted fold. This deliberate correction means the selected
models need not be identical to an old notebook run.

Optional boosting libraries are imported only when their models are requested.
All estimators use CPU-compatible settings instead of a hard-coded GPU index.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import NotFittedError
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    ARDRegression,
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lars,
    Lasso,
    LassoLars,
    LinearRegression,
    OrthogonalMatchingPursuit,
    PassiveAggressiveRegressor,
    RANSACRegressor,
    Ridge,
    TheilSenRegressor,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor

Array = NDArray[np.float64]

MODEL_NAMES: tuple[str, ...] = (
    "linear", "ridge", "lasso", "elasticnet", "lars", "lassolars", "omp",
    "bayesian_ridge", "ard", "passive_aggressive", "ransac", "theilsen",
    "huber", "kernel_ridge", "svr", "knn", "decision_tree", "extra_tree",
    "bagging", "extra_trees", "random_forest", "adaboost", "gradient_boosting",
    "hist_gradient_boosting", "xgboost", "lightgbm", "catboost", "mlp",
)


def make_estimator(name: str, seed: int = 1011, n_jobs: int = 1) -> Any:
    """Create one of the 28 regressors used by the original notebooks.

    Args:
        name: A name in ``MODEL_NAMES``.
        seed: Seed for estimators that expose ``random_state``.
        n_jobs: CPU workers for estimators that expose parallelism.

    Returns:
        An unfitted regressor with notebook defaults and portable device settings.

    Raises:
        ValueError: The model name is unknown.
        ImportError: A requested optional boosting dependency is unavailable.
    """
    factories = {
        "linear": lambda: LinearRegression(n_jobs=n_jobs),
        "ridge": lambda: Ridge(random_state=seed),
        "lasso": lambda: Lasso(random_state=seed),
        "elasticnet": lambda: ElasticNet(random_state=seed),
        "lars": lambda: Lars(random_state=seed),
        "lassolars": lambda: LassoLars(random_state=seed),
        "omp": OrthogonalMatchingPursuit,
        "bayesian_ridge": BayesianRidge,
        "ard": ARDRegression,
        "passive_aggressive": lambda: PassiveAggressiveRegressor(random_state=seed),
        "ransac": lambda: RANSACRegressor(random_state=seed),
        "theilsen": lambda: TheilSenRegressor(n_jobs=n_jobs, random_state=seed),
        "huber": HuberRegressor,
        "kernel_ridge": KernelRidge,
        "svr": SVR,
        "knn": lambda: KNeighborsRegressor(n_jobs=n_jobs),
        "decision_tree": lambda: DecisionTreeRegressor(random_state=seed),
        "extra_tree": lambda: ExtraTreeRegressor(random_state=seed),
        "bagging": lambda: BaggingRegressor(n_jobs=n_jobs, random_state=seed),
        "extra_trees": lambda: ExtraTreesRegressor(n_jobs=n_jobs, random_state=seed),
        "random_forest": lambda: RandomForestRegressor(n_jobs=n_jobs, random_state=seed),
        "adaboost": lambda: AdaBoostRegressor(random_state=seed),
        "gradient_boosting": lambda: GradientBoostingRegressor(random_state=seed),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(random_state=seed),
        "mlp": lambda: MLPRegressor(random_state=seed),
    }
    if name in factories:
        return factories[name]()
    if name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError("Install xgboost or remove 'xgboost' from --models.") from exc
        return XGBRegressor(tree_method="hist", n_jobs=n_jobs, random_state=seed)
    if name == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:
            raise ImportError("Install lightgbm or remove 'lightgbm' from --models.") from exc
        return LGBMRegressor(n_jobs=n_jobs, random_state=seed)
    if name == "catboost":
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:
            raise ImportError("Install catboost or remove 'catboost' from --models.") from exc
        return CatBoostRegressor(
            task_type="CPU", thread_count=n_jobs, verbose=False,
            random_state=seed, allow_writing_files=False,
        )
    raise ValueError(f"Unknown model {name!r}; choose from {', '.join(MODEL_NAMES)}.")


def _make_scaler(name: str) -> Any | None:
    """Return an unfitted scaler, or None for an identity transform."""
    return {
        "none": lambda: None,
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
    }[name]()


def _numeric_matrix(X: Any, *, expected_features: int | None = None) -> Array:
    """Validate a nonempty finite two-dimensional design matrix."""
    try:
        array = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must contain numeric values.") from exc
    if array.ndim != 2 or min(array.shape) == 0:
        raise ValueError("X must be a nonempty two-dimensional matrix.")
    if expected_features is not None and array.shape[1] != expected_features:
        raise ValueError(
            f"Expected {expected_features} features, received {array.shape[1]}."
        )
    if not np.isfinite(array).all():
        raise ValueError("X contains NaN or infinite values; preprocess them first.")
    return array


def _numeric_target(y: Any, n_samples: int) -> Array:
    """Validate a finite single-output target without silently flattening columns."""
    try:
        array = np.asarray(y, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must contain numeric values.") from exc
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1 or len(array) != n_samples:
        raise ValueError("y must have shape (n_samples,) or (n_samples, 1).")
    if not np.isfinite(array).all():
        raise ValueError("y contains NaN or infinite values.")
    return array


def _rmse(y: Array, prediction: Array) -> float:
    """Compute RMSE without relying on a version-specific sklearn keyword."""
    return float(np.sqrt(np.mean(np.square(y - prediction))))


@dataclass
class _FoldPredictor:
    """Keep the exact fitted scaler and regressor used by one CV fold."""

    estimator: Any
    scaler: Any | None

    def predict(self, X: Array) -> Array:
        """Apply the fold's preprocessing and validate its predictions."""
        transformed = self.scaler.transform(X) if self.scaler is not None else X
        prediction = np.asarray(self.estimator.predict(transformed), dtype=np.float64).reshape(-1)
        if len(prediction) != len(X) or not np.isfinite(prediction).all():
            raise ValueError("A base estimator returned nonfinite or misaligned predictions.")
        return prediction


class StackingEnsemble(RegressorMixin, BaseEstimator):
    """Select and train notebook-style, single-output OOF stacking.

    Selection reserves a 25% random holdout. Each candidate's score uses the
    mean of its CV models, and the selected models are then refitted on the
    complete dataset with fresh out-of-fold predictions. Selection scores are
    tuning diagnostics, not an unbiased final performance estimate.

    Args:
        model_names: Candidate names. None requests all original 28 estimators.
        n_splits: Number of shuffled KFold splits in selection and final fitting.
        best_n: Maximum number of candidates retained after holdout ranking.
        meta_mode: ``concat`` for tutorial stacking, ``mean`` for flow stacking.
        select_best_count: Search the best prefix length from 1 through best_n.
        scaler: ``none``, ``standard``, ``minmax``, or ``robust``.
        seed: Random seed used by splitting and supported estimators.
        n_jobs: Number of CPU workers, or -1 for all available workers.
        scaling_scope: ``fold`` fits each scaler on fold training rows only;
            ``train`` fits on the entire training portion before CV, matching
            notebook scaling. The latter exposes validation-feature statistics.

    Attributes:
        selected_names_: Candidate names in holdout-rank order.
        fold_models_: All final fold predictors, keyed by candidate name.
        meta_model_: LinearRegression fitted on final OOF meta features.
        report_: JSON-compatible selection diagnostics and configuration.
    """

    def __init__(
        self,
        model_names: Sequence[str] | None = None,
        n_splits: int = 10,
        best_n: int = 3,
        meta_mode: str = "concat",
        select_best_count: bool = False,
        scaler: str = "standard",
        seed: int = 1011,
        n_jobs: int = 1,
        scaling_scope: str = "fold",
    ) -> None:
        self.model_names = model_names
        self.n_splits = n_splits
        self.best_n = best_n
        self.meta_mode = meta_mode
        self.select_best_count = select_best_count
        self.scaler = scaler
        self.seed = seed
        self.n_jobs = n_jobs
        self.scaling_scope = scaling_scope

    def _validate_configuration(self) -> list[str]:
        """Reject unsupported names and settings before starting expensive fits."""
        if isinstance(self.model_names, str):
            raise ValueError("model_names must be a sequence of names, not a string.")
        names = list(MODEL_NAMES if self.model_names is None else self.model_names)
        if not names or len(set(names)) != len(names):
            raise ValueError("model_names must be nonempty and contain no duplicates.")
        unknown = set(names).difference(MODEL_NAMES)
        if unknown:
            raise ValueError(f"Unknown models: {sorted(unknown)}.")
        if isinstance(self.n_splits, bool) or not isinstance(self.n_splits, int) or self.n_splits < 2:
            raise ValueError("n_splits must be an integer of at least 2.")
        if isinstance(self.best_n, bool) or not isinstance(self.best_n, int) or self.best_n < 1:
            raise ValueError("best_n must be a positive integer.")
        if self.meta_mode not in {"concat", "mean"}:
            raise ValueError("meta_mode must be 'concat' or 'mean'.")
        if self.scaler not in {"none", "standard", "minmax", "robust"}:
            raise ValueError("scaler must be none, standard, minmax, or robust.")
        if self.scaling_scope not in {"fold", "train"}:
            raise ValueError("scaling_scope must be 'fold' or 'train'.")
        if isinstance(self.n_jobs, bool) or not isinstance(self.n_jobs, int) or self.n_jobs == 0 or self.n_jobs < -1:
            raise ValueError("n_jobs must be a positive integer or -1.")
        return names

    def _meta_features(self, predictions: Array) -> Array:
        """Use either per-model features or the notebook's mean feature."""
        return predictions.mean(axis=1, keepdims=True) if self.meta_mode == "mean" else predictions

    def _fit_cv(
        self,
        X: Array,
        y: Array,
        names: Sequence[str],
        external_X: Array | None = None,
        *,
        keep_models: bool,
    ) -> tuple[Array, Array | None, dict[str, list[_FoldPredictor]]]:
        """Fit cloned fold estimators and construct aligned OOF predictions."""
        splits = list(KFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.seed
        ).split(X))
        smallest_fold = min(len(train) for train, _ in splits)
        if "knn" in names and smallest_fold < 5:
            raise ValueError(
                f"knn retains the notebook's n_neighbors=5, but the smallest "
                f"training fold contains {smallest_fold} samples. Add data or "
                "remove knn from the candidate list."
            )
        shared_scaler = None
        if self.scaling_scope == "train":
            shared_scaler = _make_scaler(self.scaler)
            if shared_scaler is not None:
                shared_scaler.fit(X)
        oof = np.empty((len(X), len(names)), dtype=np.float64)
        external = (
            np.zeros((len(external_X), len(names)), dtype=np.float64)
            if external_X is not None else None
        )
        retained: dict[str, list[_FoldPredictor]] = {}
        for model_index, name in enumerate(names):
            template = make_estimator(name, self.seed, self.n_jobs)
            fitted_models: list[_FoldPredictor] = []
            for fold_index, (train_index, valid_index) in enumerate(splits):
                scaler = shared_scaler
                if self.scaling_scope == "fold":
                    scaler = _make_scaler(self.scaler)
                    if scaler is not None:
                        scaler.fit(X[train_index])
                transformed = scaler.transform(X[train_index]) if scaler is not None else X[train_index]
                estimator = clone(template)
                try:
                    estimator.fit(transformed, y[train_index])
                except (ValueError, RuntimeError) as exc:
                    raise ValueError(
                        f"Model {name!r}, fold {fold_index + 1}, failed to fit: {exc}"
                    ) from exc
                fold = _FoldPredictor(estimator, scaler)
                oof[valid_index, model_index] = fold.predict(X[valid_index])
                if external is not None and external_X is not None:
                    external[:, model_index] += fold.predict(external_X) / len(splits)
                if keep_models:
                    fitted_models.append(fold)
            if keep_models:
                retained[name] = fitted_models
        return oof, external, retained

    def fit(self, X: Any, y: Any) -> StackingEnsemble:
        """Select base models and fit the final fold ensemble and meta regressor.

        Args:
            X: Finite numeric features with shape ``(n_samples, n_features)``.
            y: Finite targets with shape ``(n_samples,)`` or ``(n_samples, 1)``.

        Returns:
            This fitted estimator.

        Raises:
            ValueError: Inputs, configuration, or CV training sizes are invalid.
            ImportError: An explicitly requested optional model is unavailable.
        """
        names = self._validate_configuration()
        matrix = _numeric_matrix(X)
        target = _numeric_target(y, len(matrix))
        selection_size = len(matrix) - int(np.ceil(len(matrix) * 0.25))
        if selection_size < self.n_splits:
            raise ValueError(
                f"The 75% model-selection training split has {selection_size} "
                f"rows, fewer than n_splits={self.n_splits}. Add data or reduce n_splits."
            )
        X_train, X_holdout, y_train, y_holdout = train_test_split(
            matrix, target, test_size=0.25, random_state=self.seed
        )
        selection_oof, selection_predictions, _ = self._fit_cv(
            X_train, y_train, names, X_holdout, keep_models=False
        )
        assert selection_predictions is not None
        scores = {name: _rmse(y_holdout, selection_predictions[:, index])
                  for index, name in enumerate(names)}
        ranked_indices = sorted(range(len(names)), key=lambda index: scores[names[index]])
        candidates = ranked_indices[:min(self.best_n, len(names))]
        prefix_scores: dict[str, float] = {}
        counts = range(1, len(candidates) + 1) if self.select_best_count else [len(candidates)]
        for count in counts:
            selected = candidates[:count]
            meta = LinearRegression(n_jobs=self.n_jobs)
            meta.fit(self._meta_features(selection_oof[:, selected]), y_train)
            prediction = meta.predict(self._meta_features(selection_predictions[:, selected]))
            prefix_scores[str(count)] = _rmse(y_holdout, prediction)
        selected_count = int(min(prefix_scores, key=prefix_scores.__getitem__))
        selected_names = [names[index] for index in candidates[:selected_count]]
        oof, _, fold_models = self._fit_cv(matrix, target, selected_names, keep_models=True)
        meta_model = LinearRegression(n_jobs=self.n_jobs)
        meta_model.fit(self._meta_features(oof), target)

        self.selected_names_ = selected_names
        self.fold_models_ = fold_models
        self.meta_model_ = meta_model
        self.n_features_in_ = matrix.shape[1]
        self.report_ = {
            "candidate_names": names,
            "selected_names": selected_names,
            "base_holdout_rmse": scores,
            "prefix_holdout_rmse": prefix_scores,
            "selection_holdout_rmse": prefix_scores[str(selected_count)],
            "selection_train_rows": len(X_train),
            "selection_holdout_rows": len(X_holdout),
            "n_splits": self.n_splits,
            "meta_mode": self.meta_mode,
            "scaler": self.scaler,
            "scaling_scope": self.scaling_scope,
            "seed": self.seed,
            "notes": [
                "Model ranking uses mean predictions across folds, correcting last-fold-only notebook ranking.",
                "Holdout scores were used for model selection and are tuning diagnostics, not an unbiased final estimate.",
            ],
        }
        return self

    def predict(self, X: Any) -> Array:
        """Average each base model's folds, then apply the fitted meta regressor.

        Args:
            X: Finite numeric matrix in the same feature order as during fitting.

        Returns:
            One prediction per row with shape ``(n_samples,)``.

        Raises:
            NotFittedError: ``fit`` has not completed successfully.
            ValueError: Shape or finite-value checks fail.
        """
        if not hasattr(self, "meta_model_"):
            raise NotFittedError("Call fit before predict.")
        matrix = _numeric_matrix(X, expected_features=self.n_features_in_)
        base_predictions = np.empty((len(matrix), len(self.selected_names_)), dtype=np.float64)
        for index, name in enumerate(self.selected_names_):
            folds = self.fold_models_[name]
            averaged = np.zeros(len(matrix), dtype=np.float64)
            for fold in folds:
                averaged += fold.predict(matrix) / len(folds)
            base_predictions[:, index] = averaged
        prediction = np.asarray(
            self.meta_model_.predict(self._meta_features(base_predictions)), dtype=np.float64
        ).reshape(-1)
        if not np.isfinite(prediction).all():
            raise ValueError("The meta estimator produced nonfinite predictions.")
        return prediction
