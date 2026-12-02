"""Domain transforms with the original search spaces and numerical behavior."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Literal, cast

import numpy as np
import pandas as pd
from scipy import signal
from tqdm import trange

if TYPE_CHECKING:
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

LOGGER = logging.getLogger(__name__)


def _correlation_score(features: pd.DataFrame, targets: pd.DataFrame) -> float:
    """Return the original absolute-correlation sum over the first 47 rows."""
    joined = pd.concat([features, targets], axis=1)
    return float(joined.corr().filter(regex="Y").abs().iloc[:47].sum().sum())


def _ewm(
    data: pd.DataFrame, com: float, statistic: Literal["mean", "std"]
) -> pd.DataFrame:
    """Apply EWM and preserve the original first-row standard-deviation fill."""
    window = data.ewm(com=com, adjust=True)
    result = window.mean() if statistic == "mean" else window.std()
    if statistic == "std":
        result.loc[0, :] = result.loc[1, :]
    return result


def _rolling(
    data: pd.DataFrame, window: int, statistic: Literal["mean", "std"]
) -> pd.DataFrame:
    """Apply rolling statistics and preserve label-based leading-row fills."""
    rolling = data.rolling(window=window)
    result = rolling.mean() if statistic == "mean" else rolling.std()
    result.loc[: window - 2, :] = result.loc[window - 1, :].values
    return result


def _importance_score(
    model: MultiOutputRegressor,
    features: pd.DataFrame,
    target_count: int,
    prefix: str,
) -> float:
    """Return the original mean share of derived features in each top 25."""
    total = 25
    score = 0.0
    for index in range(target_count):
        importance = pd.DataFrame(
            sorted(zip(model.estimators_[index].feature_importances_, features.columns)),
            columns=["Value", "Feature"],
        )
        selected = importance.sort_values(by="Value", ascending=False).iloc[:total]
        count = selected[selected["Feature"].str.contains(prefix)].shape[0]
        score += count / total
    return score / target_count


class SmoothingTransform:
    """Search and generate the original EWM and rolling features.

    Args:
        X_train: Training features, preserving the original row order and index.
        y_train: Training targets aligned with X_train.
        X_test: Test features with their own zero-based index.
        search_max_value: Upper bound for the correlation search grids.
    """

    def __init__(
        self,
        X_train: pd.DataFrame,
        y_train: pd.DataFrame,
        X_test: pd.DataFrame,
        search_max_value: int,
    ) -> None:
        """Store datasets and initialize the selected parameters."""
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.search_max_value = search_max_value
        self.best_mean_com: int | None = None
        self.best_std_com: int | None = None
        self.best_mean_window: int | None = None
        self.best_std_window: int | None = None
        self.best_com_ft: int | None = None
        self.best_window_ft: int | None = None
        self.rolling_std_score_list: list[float] = []

    def search_best_param_by_corr(self) -> None:
        """Select separate mean/std parameters using the original 100-point grids.

        Notes:
            Selected COM values are truncated to integers, as in the source.
            Rolling window 1 and EWM COM 0 retain their original NaN behavior.
        """
        search_list = np.linspace(0, self.search_max_value, 100)
        mean_scores: list[float] = []
        std_scores: list[float] = []
        LOGGER.info("Search Best EWM Parameter by correlation...")
        for index in trange(len(search_list)):
            com = search_list[index]
            mean_scores.append(_correlation_score(_ewm(self.X_train, com, "mean"), self.y_train))
            std_scores.append(_correlation_score(_ewm(self.X_train, com, "std"), self.y_train))
        self.best_mean_com = int(search_list[np.array(mean_scores).argmax()])
        self.best_std_com = int(search_list[np.array(std_scores).argmax()])

        search_list = np.linspace(1, self.search_max_value, 100)
        mean_scores = []
        std_scores = []
        LOGGER.info("Search Best Rolling Parameter by correlation...")
        for index in trange(len(search_list)):
            window = int(search_list[index])
            mean_scores.append(
                _correlation_score(_rolling(self.X_train, window, "mean"), self.y_train)
            )
            std_scores.append(
                _correlation_score(_rolling(self.X_train, window, "std"), self.y_train)
            )
        self.best_mean_window = int(search_list[np.array(mean_scores).argmax()])
        self.best_std_window = int(search_list[np.array(std_scores).argmax()])
        self.rolling_std_score_list = std_scores

    def search_best_param_by_feature_importance(
        self, model: MultiOutputRegressor
    ) -> None:
        """Select smoothing parameters by their share of top-25 importances.

        Args:
            model: Reused multioutput estimator exposing feature_importances_.
        """
        grids = (
            ("ewm_mean", np.linspace(0.1, 20, 100)),
            ("rolling_mean", np.linspace(1, 100, 100)),
        )
        for prefix, values in grids:
            scores: list[float] = []
            label = "EWM" if prefix == "ewm_mean" else "Rolling"
            LOGGER.info("Search Best %s Parameter by feature importance...", label)
            for index in trange(len(values)):
                value = values[index]
                if prefix == "ewm_mean":
                    transformed = _ewm(self.X_train, value, "mean")
                    parameter = value
                else:
                    parameter = int(value)
                    transformed = _rolling(self.X_train, parameter, "mean")
                transformed.columns = [f"{prefix}_{column}" for column in self.X_train.columns]
                features = pd.concat([self.X_train, transformed], axis=1)
                model.fit(features, self.y_train)
                score = _importance_score(model, features, len(self.y_train.columns), prefix)
                parameter_name = "COM" if prefix == "ewm_mean" else "window"
                LOGGER.info("%s = %s SCORE = %s", parameter_name, parameter, score)
                scores.append(score)
            best = int(values[np.array(scores).argmax()])
            if prefix == "ewm_mean":
                self.best_com_ft = best
            else:
                self.best_window_ft = best

    # Preserve existing callers of the misspelled public methods.
    serach_best_param_by_corr = search_best_param_by_corr
    serach_best_param_by_feature_importance = search_best_param_by_feature_importance

    def data_transform(
        self, data_type: str = "train", feature_type: str = "corr"
    ) -> pd.DataFrame:
        """Generate mean/std EWM and rolling features in their original order.

        Args:
            data_type: Use test data for "test"; otherwise use training data.
            feature_type: Use correlation parameters for "corr"; otherwise use
                feature-importance parameters, matching the original fallback.

        Returns:
            Four feature blocks with the original suffixes and column order.
        """
        data = self.X_test if data_type == "test" else self.X_train
        if feature_type == "corr":
            mean_com, std_com = self.best_mean_com, self.best_std_com
            mean_window, std_window = self.best_mean_window, self.best_std_window
            suffix = "corr"
        else:
            mean_com = std_com = self.best_com_ft
            mean_window = std_window = self.best_window_ft
            suffix = "ft"
        blocks = (
            ("ewm_mean", _ewm(data, cast(int, mean_com), "mean")),
            ("ewm_std", _ewm(data, cast(int, std_com), "std")),
            ("rolling_mean", _rolling(data, cast(int, mean_window), "mean")),
            ("rolling_std", _rolling(data, cast(int, std_window), "std")),
        )
        for prefix, frame in blocks:
            frame.columns = [f"{prefix}_{column}_{suffix}" for column in frame.columns]
        return pd.concat([frame for _, frame in blocks], axis=1)


class DifferencingTransform:
    """Select and apply the original repeated-differencing transform.

    Args:
        X_train: Training features in their original row order.
        y_train: Training targets aligned with X_train.
        X_test: Test features.
        trial: Number of differencing orders to evaluate, starting at one.
    """

    def __init__(
        self, X_train: pd.DataFrame, y_train: pd.DataFrame,
        X_test: pd.DataFrame, trial: int,
    ) -> None:
        """Store datasets and the search length."""
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.trial = trial
        self.best_cnt: int | None = None

    def search_best_param(self) -> None:
        """Select the differencing order maximizing the original correlation."""
        features = self.X_train
        scores: list[float] = []
        for index in trange(self.trial):
            count = index + 1
            features = features.diff()
            filled = features.copy()
            filled.iloc[:count, :] = filled.iloc[count, :].values
            scores.append(_correlation_score(filled, self.y_train))
        self.best_cnt = cast(int, np.array(scores).argmax() + 1)

    serach_best_param = search_best_param

    def data_transform(self, _type: str = "train") -> pd.DataFrame:
        """Apply the selected order and copy the first valid row over its prefix.

        Args:
            _type: Use test data for "test"; otherwise use training data.

        Returns:
            Differenced features retaining the original column names.
        """
        data = self.X_test if _type == "test" else self.X_train
        count = cast(int, self.best_cnt)
        for _ in range(count):
            data = data.diff()
        data.iloc[:count, :] = data.iloc[count, :].values
        return data


class ByLowPassTransform:
    """Search and apply Butterworth filtering using the original correlation score.

    Args:
        X_train: Training features in their original row order.
        y_train: Training targets aligned with X_train.
        X_test: Test features.
        max_N: Maximum Butterworth filter order, inclusive.
    """

    def __init__(
        self, X_train: pd.DataFrame, y_train: pd.DataFrame,
        X_test: pd.DataFrame, max_N: int,
    ) -> None:
        """Store datasets and initialize filter-search results."""
        self.X_train = X_train
        self.feature_list = X_train.columns.tolist()
        self.y_train = y_train
        self.X_test = X_test
        self.max_N = max_N
        self.best_param: tuple[float, float] | None = None
        self.score: np.ndarray | None = None
        self.param: list[tuple[float, float]] | None = None

    def _filter(self, data: pd.DataFrame, order: float, cutoff: float) -> pd.DataFrame:
        """Filter columns individually and retain the original fresh RangeIndex."""
        numerator, denominator = signal.butter(order, cutoff, btype="lowpass")
        result = pd.DataFrame()
        for feature in self.feature_list:
            result[feature] = signal.filtfilt(numerator, denominator, data[feature].values)
        return result

    def search_best_param(self) -> None:
        """Evaluate every original cutoff/order pair in its original order."""
        orders = np.linspace(1, self.max_N, self.max_N)
        cutoffs = np.linspace(0.1, 0.99, 100)
        scores: list[float] = []
        parameters: list[tuple[float, float]] = []
        LOGGER.info("Search Best Low Pass Filter Parameter by feature importance...")
        for index in trange(len(cutoffs)):
            cutoff = cutoffs[index]
            for order in orders:
                features = self._filter(self.X_train, order, cutoff)
                scores.append(_correlation_score(features, self.y_train))
                parameters.append((order, cutoff))
        self.best_param = parameters[np.array(scores).argmax()]
        self.score = np.array(scores)
        self.param = parameters

    serach_best_param = search_best_param

    def data_transform(self, _type: str = "train") -> pd.DataFrame:
        """Filter a dataset with the selected Butterworth parameters.

        Args:
            _type: Use test data for "test"; otherwise use training data.

        Returns:
            Filtered columns prefixed with "lowpass_".
        """
        data = self.X_test if _type == "test" else self.X_train
        order, cutoff = cast(tuple[float, float], self.best_param)
        result = self._filter(data, order, cutoff)
        result.columns = [f"lowpass_{column}" for column in result.columns]
        return result


class FourierTransform:
    """Generate raw/scaled FFT features while preserving the original casting.

    Args:
        X_train: Training features used to fit the supplied scaler.
        y_train: Training targets, retained for public-API compatibility.
        X_test: Test features transformed with the training scaler.
        scaler: Scikit-learn-compatible scaler.
        fft: Original FFT callable; no axis or other options are injected.
    """

    def __init__(
        self,
        X_train: pd.DataFrame,
        y_train: pd.DataFrame,
        X_test: pd.DataFrame,
        scaler: StandardScaler | MinMaxScaler | RobustScaler,
        fft: Callable[[pd.DataFrame | np.ndarray], np.ndarray],
    ) -> None:
        """Fit the scaler on training features and retain both scaled arrays."""
        self.colum_names = X_train.columns.tolist()
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.scaler = scaler
        self.scaled_X_train = scaler.fit_transform(X_train)
        self.scaled_X_test = scaler.transform(X_test)
        self.fft = fft

    def data_transform(self, data_type: str = "train", _type: str = "scale") -> pd.DataFrame:
        """Return FFT values cast directly to float32, discarding imaginary parts.

        Args:
            data_type: Use test data for "test"; otherwise use training data.
            _type: Return scaled FFT for "scale"; otherwise return raw FFT.

        Returns:
            FFT features with the original prefixes and a fresh RangeIndex.
        """
        data = self.X_test if data_type == "test" else self.X_train
        scaled = self.scaled_X_test if data_type == "test" else self.scaled_X_train
        # Both transforms run on each call, preserving the callable's invocation order.
        raw_fft = self.fft(data).astype("float32")
        scaled_fft = self.fft(scaled).astype("float32")
        raw_frame = pd.DataFrame(raw_fft, columns=self.colum_names)
        raw_frame.columns = [f"raw_fft_{column}" for column in raw_frame.columns]
        scaled_frame = pd.DataFrame(scaled_fft, columns=self.colum_names)
        scaled_frame.columns = [f"scale_fft_{column}" for column in scaled_frame.columns]
        return scaled_frame if _type == "scale" else raw_frame
