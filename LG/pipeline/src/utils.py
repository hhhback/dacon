"""Reproducibility and the original LG dataset preparation utilities."""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from tqdm import trange

DEFAULT_SEED = 1011
LOGGER = logging.getLogger(__name__)


def set_seeds(seed: int = DEFAULT_SEED) -> None:
    """Seed Python and NumPy and set the hash seed for child processes.

    Args:
        seed: Seed shared by data preparation and estimators.

    Note:
        PYTHONHASHSEED does not change the current interpreter's hash seed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def split_dataset(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split columns and concatenate training and test features in row order.

    Args:
        train_df: Training table containing ID, X columns, and Y columns.
        test_df: Test table containing ID and X columns.

    Returns:
        Combined features, training features, targets, and test features.
        Regex matching and column order follow the original implementation.
    """
    train_df = train_df.drop(columns=["ID"])
    test_df = test_df.drop(columns=["ID"])
    X_train = train_df.filter(regex="X")
    y_train = train_df.filter(regex="Y")
    X_test = test_df.filter(regex="X")
    X_all = pd.concat([X_train, X_test], axis=0).reset_index(drop=True)
    return X_all, X_train, y_train, X_test


def outlier_imputation(
    inp_df: pd.DataFrame, point_threshold: int, seed: int = DEFAULT_SEED
) -> pd.DataFrame:
    """Replace only observations tied for the maximum anomaly score.

    Args:
        inp_df: Combined train/test features with the original row order.
        point_threshold: Skip a column if the number of maximum-score rows
            exceeds this value.
        seed: IsolationForest seed; defaults to the original value of 1011.

    Returns:
        A copy with eligible anomalies replaced by the mean over the label
        slice ``index - 5:index``, including the anomalous row. All replacement
        values for a column are calculated before any replacement is applied.
    """
    LOGGER.info("Start outlier imputation")
    result = inp_df.copy()
    columns = result.columns.tolist()
    for index in trange(len(columns)):
        column = columns[index]
        scaled = StandardScaler().fit_transform(
            result[column].values.reshape(-1, 1)
        )
        data = pd.DataFrame(scaled)
        model = IsolationForest(contamination=0.1, random_state=seed)
        model.fit(data)
        scores = abs(model.score_samples(data[0].values.reshape(-1, 1)))
        mask = scores == scores.max()
        if mask.sum() > point_threshold:
            continue
        values = result[[column]].copy()
        indices = values.index[mask].tolist()
        replacements = [values.loc[row - 5:row, column].mean() for row in indices]
        values.loc[mask, column] = replacements
        result[column] = values[column]
    return result


# Preserve imports used by the original code and notebooks.
outier_imputation = outlier_imputation
