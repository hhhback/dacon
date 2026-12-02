"""Build the original clean/noise feature tables from explicit CSV paths."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.fft import fft
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler

if __package__:
    from .feature import ByLowPassTransform, FourierTransform, SmoothingTransform
    from .utils import DEFAULT_SEED, outier_imputation, set_seeds, split_dataset
else:
    from feature import ByLowPassTransform, FourierTransform, SmoothingTransform
    from utils import DEFAULT_SEED, outier_imputation, set_seeds, split_dataset

DROP_COLUMNS = ["X_02", "X_04", "X_23", "X_47", "X_48"]
LOGGER = logging.getLogger(__name__)


def build_feature_regressor(seed: int = DEFAULT_SEED) -> MultiOutputRegressor:
    """Create the original importance-search estimator.

    Args:
        seed: LightGBM random seed.

    Returns:
        Multi-output LightGBM with every original hyperparameter retained.
    """
    return MultiOutputRegressor(
        LGBMRegressor(
            class_weight="balanced",
            drop_rate=0.9,
            min_data_in_leaf=100,
            max_bin=255,
            n_estimators=500,
            min_sum_hessian_in_leaf=1,
            importance_type="gain",
            learning_rate=0.1,
            bagging_fraction=0.85,
            colsample_bytree=1.0,
            feature_fraction=0.1,
            lambda_l1=5.0,
            lambda_l2=3.0,
            max_depth=9,
            min_child_samples=55,
            min_child_weight=5.0,
            min_split_gain=0.1,
            num_leaves=45,
            subsample=0.75,
            n_jobs=-1,
            random_state=seed,
        )
    )


def save_pickle(
    base_path: str | Path,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.DataFrame,
) -> None:
    """Save raw feature and target tables with the original filenames.

    Args:
        base_path: Output directory.
        X_train: Training features.
        X_test: Test features.
        y_train: Training targets.
    """
    destination = Path(base_path)
    destination.mkdir(parents=True, exist_ok=True)
    for table, name in zip(
        (X_train, X_test, y_train), ("X_train_df", "X_test_df", "y_train_df")
    ):
        table.to_pickle(destination / f"{name}.pkl")


def save_npy(
    base_path: str | Path,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
) -> None:
    """Save scaled arrays with the original filenames.

    Args:
        base_path: Output directory.
        X_train: Scaled training features.
        X_test: Scaled test features.
        y_train: Unscaled training targets.
    """
    destination = Path(base_path)
    destination.mkdir(parents=True, exist_ok=True)
    for array, name in zip(
        (X_train, X_test, y_train), ("X_train_df", "X_test_df", "y_train_df")
    ):
        np.save(destination / f"{name}.npy", array)


def scaling_datasets(
    datasets: Sequence[pd.DataFrame], scaler: StandardScaler | MinMaxScaler
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode independently and fit the scaler on the training table.

    Args:
        datasets: Training features, test features, and targets, in that order.
        scaler: Scaler fitted in place.

    Returns:
        Scaled training features, scaled test features, and unscaled targets.
    """
    X_train = pd.get_dummies(datasets[0], drop_first=True)
    X_test = pd.get_dummies(datasets[1], drop_first=True)
    return (
        scaler.fit_transform(X_train),
        scaler.transform(X_test),
        datasets[2].values,
    )


def run_preprocessing(
    train_path: str | Path,
    test_path: str | Path,
    refine_dir: str | Path,
    seed: int = DEFAULT_SEED,
) -> None:
    """Run the original feature search and save both feature variants.

    Args:
        train_path: Training CSV path.
        test_path: Test CSV path.
        refine_dir: Root output directory for clean/noise artifacts.
        seed: Seed used by IsolationForest and the feature-search model.

    Note:
        Combined train/test imputation, search ranges, possible NaNs, FFT
        behavior, and feature ordering are deliberately unchanged.
    """
    set_seeds(seed)
    train = pd.read_csv(train_path).drop(columns=DROP_COLUMNS)
    test = pd.read_csv(test_path).drop(columns=DROP_COLUMNS)
    X_all, X_train, y_train, X_test = split_dataset(train, test)
    cleaned = outier_imputation(X_all, 30, seed=seed)
    train_size = len(X_train)
    X_train = cleaned.iloc[:train_size].reset_index(drop=True)
    X_test = cleaned.iloc[train_size:].reset_index(drop=True)
    y_train = y_train.copy()
    scaler = StandardScaler()
    smoothing = SmoothingTransform(X_train, y_train, X_test, 5000)
    lowpass = ByLowPassTransform(X_train, y_train, X_test, 10)
    fourier = FourierTransform(X_train, y_train, X_test, scaler, fft)

    smoothing.serach_best_param_by_feature_importance(build_feature_regressor(seed))
    smoothing.serach_best_param_by_corr()
    lowpass.serach_best_param()

    ft_train = smoothing.data_transform("train", "ft")
    ft_test = smoothing.data_transform("test", "ft")
    corr_train = smoothing.data_transform("train", "corr")
    corr_test = smoothing.data_transform("test", "corr")
    lowpass_train = lowpass.data_transform("train")
    lowpass_test = lowpass.data_transform("test")
    scaled_fft_train = fourier.data_transform("train", "scale")
    scaled_fft_test = fourier.data_transform("test", "scale")
    raw_fft_train = fourier.data_transform("train", "raw")
    raw_fft_test = fourier.data_transform("test", "raw")

    variants = (
        ("noise", ft_train, ft_test),
        ("clean", corr_train, corr_test),
    )
    for name, smooth_train, smooth_test in variants:
        train_features = pd.concat(
            [X_train, smooth_train, lowpass_train, scaled_fft_train, raw_fft_train],
            axis=1,
        )
        test_features = pd.concat(
            [X_test, smooth_test, lowpass_test, scaled_fft_test, raw_fft_test],
            axis=1,
        )
        LOGGER.info("%s: train=%s test=%s", name, train_features.shape, test_features.shape)
        output = Path(refine_dir) / name
        save_pickle(output / "raw", train_features, test_features, y_train)
        scaled = scaling_datasets([train_features, test_features, y_train], scaler)
        save_npy(output / "scale", *scaled)


def main(argv: Sequence[str] | None = None) -> None:
    """Run preprocessing from CLI arguments.

    Args:
        argv: Argument sequence; defaults to the process command line.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", type=Path, required=True)
    parser.add_argument("--test-path", type=Path, required=True)
    parser.add_argument("--refine-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_preprocessing(args.train_path, args.test_path, args.refine_dir, args.seed)


if __name__ == "__main__":
    main()
