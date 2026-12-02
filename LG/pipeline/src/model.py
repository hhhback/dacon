"""K-fold stacking with the original LG competition scoring and averaging."""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

LOGGER = logging.getLogger(__name__)


class Regressor(Protocol):
    """Structural interface implemented by the base estimators."""

    def fit(self, X: np.ndarray, y: np.ndarray | pd.DataFrame) -> Any:
        """Fit the estimator to features and targets."""
        ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return a prediction for each row and target."""
        ...


def _save_model(model: Any, directory: str | Path | None, filename: str) -> None:
    """Serialize a model to an explicitly supplied directory.

    Args:
        model: Fitted estimator to serialize.
        directory: Destination supplied by the caller.
        filename: Filename relative to the destination.
    """
    if directory is None:
        raise ValueError("save_path is required when saving models.")
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / filename).open("wb") as stream:
        pickle.dump(model, stream)


class STACKING:
    """Average base-model predictions before fitting a linear meta-model.

    Experiment rankings intentionally use each estimator's last fold fit,
    exactly as in the original implementation. Estimators are not cloned.
    """

    def __init__(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: pd.DataFrame,
        y_test: pd.DataFrame | str | None,
        model_list: Sequence[Regressor],
        best_n: int,
        seed: int,
        _type: str,
        n_folds: int = 10,
    ) -> None:
        """Initialize stacking without fitting any estimator.

        Args:
            X_train: Training feature matrix.
            X_test: Holdout or inference feature matrix.
            y_train: Training targets in their original column order.
            y_test: Holdout targets; unused when ``_type`` is ``"real"``.
            model_list: Ordered estimators reused across folds.
            best_n: Maximum number of models considered in experiment mode.
            seed: Random seed used by shuffled K-fold splitting.
            _type: ``"real"`` for final training; otherwise experiment mode.
            n_folds: Fold count; the original default is ten.
        """
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.model_list = model_list
        self.best_n = best_n
        self.seed = seed
        self.n_folds = n_folds
        self._type = _type
        self.meta_ml_X_train: np.ndarray | None = None
        self.meta_ml_X_test: np.ndarray | None = None
        self.score: float | None = None
        self.final_select_n: int | None = None
        self.scores: dict[int, float] = {}
        self.score_index: np.ndarray | None = None
        self.score_sort_model_list: np.ndarray | None = None
        self.best_n_ml: np.ndarray | None = None

    def get_stacking_ml_datasets(
        self,
        model: Regressor,
        X_train_n: np.ndarray,
        y_train_n: np.ndarray,
        X_test_n: np.ndarray,
        n_folds: int,
        fitting: bool = True,
        save: bool = False,
        save_path: str | Path | None = None,
        model_index: int | str = "",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build out-of-fold predictions and the mean test prediction.

        Args:
            model: Estimator repeatedly fitted in place.
            X_train_n: Training feature matrix.
            y_train_n: Two-dimensional training target matrix.
            X_test_n: Holdout or inference feature matrix.
            n_folds: Number of shuffled folds.
            fitting: Whether to fit the estimator on each training fold.
            save: Whether to serialize each fold estimator.
            save_path: Explicit directory for fold models.
            model_index: Prefix in ``<model_index>_<fold>.pkl`` filenames.

        Returns:
            Out-of-fold training predictions and test predictions averaged
            over folds, both with one column per target.
        """
        if save and save_path is None:
            raise ValueError("save_path is required when save=True.")
        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=self.seed)
        train_fold_pred = np.zeros((X_train_n.shape[0], y_train_n.shape[1]))
        test_pred = np.zeros((X_test_n.shape[0], y_train_n.shape[1], n_folds))
        for fold, (train_index, valid_index) in enumerate(
            kfold.split(X_train_n, y_train_n)
        ):
            if fitting:
                model.fit(X_train_n[train_index], y_train_n[train_index])
            if save:
                _save_model(model, save_path, f"{model_index}_{fold}.pkl")
            train_fold_pred[valid_index] = model.predict(X_train_n[valid_index])
            test_pred[:, :, fold] = model.predict(X_test_n)
        return train_fold_pred, np.mean(test_pred, axis=2)

    def lg_nrmse(self, gt: np.ndarray, preds: np.ndarray) -> float:
        """Calculate the original weighted normalized RMSE.

        Args:
            gt: Ground-truth matrix in the original target order.
            preds: Prediction matrix in the same order.

        Returns:
            Sum of normalized RMSE, weighted by 1.2 for targets 0 through 7
            and 1.0 for targets 8 through 13. No denominator epsilon is added.
        """
        all_nrmse = []
        for index in range(gt.shape[1]):
            rmse = np.sqrt(mean_squared_error(gt[:, index], preds[:, index]))
            all_nrmse.append(rmse / np.mean(np.abs(gt[:, index])))
        return float(1.2 * np.sum(all_nrmse[:8]) + 1.0 * np.sum(all_nrmse[8:14]))

    def run_level0(self, save_path: str | Path | None = None) -> str | None:
        """Fit all base estimators and prepare the meta-model datasets.

        Args:
            save_path: Fold-model destination, required in real mode.

        Returns:
            The legacy completion message in real mode, otherwise ``None``.
        """
        train_predictions: list[np.ndarray] = []
        test_predictions: list[np.ndarray] = []
        LOGGER.info("Start level-0 modeling")
        for index, estimator in enumerate(self.model_list):
            start = time.perf_counter()
            LOGGER.info("Model %s: %s", index, estimator)
            train_pred, test_pred = self.get_stacking_ml_datasets(
                estimator,
                self.X_train,
                self.y_train.values,
                self.X_test,
                self.n_folds,
                save=self._type == "real",
                save_path=save_path,
                model_index=index,
            )
            train_predictions.append(train_pred)
            test_predictions.append(test_pred)
            LOGGER.info("Elapsed: %.2f sec", time.perf_counter() - start)

        if self._type == "real":
            self.meta_ml_X_train = np.array(train_predictions)
            self.meta_ml_X_test = np.array(test_predictions)
            return "Level0 Compeleted-!"

        if not isinstance(self.y_test, pd.DataFrame):
            raise ValueError("Experiment mode requires a y_test DataFrame.")
        self.scores = {
            index: self.lg_nrmse(self.y_test.values, estimator.predict(self.X_test))
            for index, estimator in enumerate(self.model_list)
        }
        self.score_index = np.array(
            list(self.scores.values()), dtype=np.float64
        ).argsort()
        # Keep fitted ensemble estimators as objects, not nested array contents.
        models = np.empty(len(self.model_list), dtype=object)
        models[:] = self.model_list
        self.score_sort_model_list = models[self.score_index]
        self.best_n_ml = self.score_sort_model_list[: self.best_n]
        selected = self.score_index[: self.best_n]
        self.meta_ml_X_train = np.array(train_predictions)[selected]
        self.meta_ml_X_test = np.array(test_predictions)[selected]
        return None

    def run_level1(
        self, save: bool = False, save_path: str | Path | None = None
    ) -> np.ndarray:
        """Fit linear regression on the mean base-model prediction.

        Args:
            save: Whether to save the meta-model in real mode.
            save_path: Directory for ``meta_clf.pkl`` when saving.

        Returns:
            Unrounded holdout or inference predictions.
        """
        if self.meta_ml_X_train is None or self.meta_ml_X_test is None:
            raise RuntimeError("Call run_level0() before run_level1().")
        if self._type == "real":
            meta_clf = LinearRegression()
            train_features = self.meta_ml_X_train.mean(axis=0)
            test_features = self.meta_ml_X_test.mean(axis=0)
            meta_clf.fit(train_features, self.y_train)
            if save:
                _save_model(meta_clf, save_path, "meta_clf.pkl")
            return meta_clf.predict(test_features)

        if not isinstance(self.y_test, pd.DataFrame):
            raise ValueError("Experiment mode requires a y_test DataFrame.")
        scores: list[float] = []
        for count in range(1, self.meta_ml_X_train.shape[0] + 1):
            meta_clf = LinearRegression()
            train_features = self.meta_ml_X_train[:count].mean(axis=0)
            test_features = self.meta_ml_X_test[:count].mean(axis=0)
            meta_clf.fit(train_features, self.y_train)
            score = self.lg_nrmse(self.y_test.values, meta_clf.predict(test_features))
            scores.append(score)
            LOGGER.info("Top %s models: lg_nrmse=%s", count, score)

        self.final_select_n = int(np.array(scores).argmin() + 1)
        LOGGER.info("Best model count: %s", self.final_select_n)
        train_features = self.meta_ml_X_train[: self.final_select_n].mean(axis=0)
        test_features = self.meta_ml_X_test[: self.final_select_n].mean(axis=0)
        # Refit the last LinearRegression instance, matching the original flow.
        meta_clf.fit(train_features, self.y_train)
        return meta_clf.predict(test_features)
