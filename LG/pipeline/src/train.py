"""Train the original clean/noise stacking models from explicit paths."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler

if __package__:
    from .model import STACKING, Regressor
    from .utils import DEFAULT_SEED, set_seeds
else:
    from model import STACKING, Regressor
    from utils import DEFAULT_SEED, set_seeds

LOGGER = logging.getLogger(__name__)
TRAIN_MODELS = {
    "noise": ("catboost",),
    "clean": ("catboost", "lightgbm", "ets"),
}
EXPERIMENT_MODELS = ("bagging", "ets", "rf", "xgboost", "catboost", "lightgbm")


def build_models(
    seed: int = DEFAULT_SEED, include_experiment: bool = False
) -> dict[str, Regressor]:
    """Construct only estimators used by the selected mode.

    Args:
        seed: Random seed passed to the original estimators.
        include_experiment: Include the six candidates named in the original
            commented-out base_ml list. XGBoost is imported only in this mode.

    Returns:
        Named estimators with the original parameters, including GPU device 0.
    """
    models: dict[str, Regressor] = {
        "catboost": MultiOutputRegressor(
            CatBoostRegressor(
                task_type="GPU", devices="0", verbose=False, random_state=seed
            )
        ),
        "lightgbm": MultiOutputRegressor(
            LGBMRegressor(n_jobs=-1, random_state=seed)
        ),
        "ets": ExtraTreesRegressor(n_jobs=-1, random_state=seed),
    }
    if include_experiment:
        from xgboost import XGBRegressor

        models.update(
            bagging=BaggingRegressor(n_jobs=-1, random_state=seed),
            rf=RandomForestRegressor(n_jobs=-1, random_state=seed),
            xgboost=XGBRegressor(
                tree_method="gpu_hist", gpu_id=0, n_jobs=-1, random_state=seed
            ),
        )
    return models


def parser(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse training arguments without deriving paths from this module.

    Args:
        argv: Argument sequence; defaults to the process command line.

    Returns:
        Validated CLI arguments.
    """
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--refine-dir", type=Path, required=True)
    argument_parser.add_argument("--model-dir", type=Path, required=True)
    argument_parser.add_argument(
        "--scaler", choices=("standard", "minmax"), default="standard"
    )
    argument_parser.add_argument("--n-cv", "--n_cv", dest="n_cv", type=int, default=10)
    argument_parser.add_argument(
        "--mode", choices=("train", "experiment"), default="train"
    )
    argument_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = argument_parser.parse_args(argv)
    if args.n_cv < 2:
        argument_parser.error("--n-cv must be at least 2.")
    return args


def make_datasets(
    datasets: Sequence[pd.DataFrame],
    scaler: StandardScaler | MinMaxScaler,
    mode: str,
    seed: int,
) -> (
    tuple[np.ndarray, np.ndarray, pd.DataFrame]
    | tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]
):
    """Apply the original holdout split, dummy encoding, and scaling.

    Args:
        datasets: Training features, training targets, and test features.
        scaler: Scaler fitted on training features, before K-fold splitting.
        mode: ``"test"`` creates a holdout; other values use the test features.
        seed: Seed for the default 25 percent holdout split.

    Returns:
        Training features, test/holdout features, training targets, and, only
        in test mode, holdout targets. Target values are never scaled.
    """
    if mode == "test":
        X_train, X_test, y_train, y_test = train_test_split(
            datasets[0], datasets[1], random_state=seed
        )
    else:
        X_train, y_train, X_test = datasets[0], datasets[1], datasets[2]
    X_train = pd.get_dummies(X_train, drop_first=True)
    X_test = pd.get_dummies(X_test, drop_first=True)
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    if mode == "test":
        return X_train, X_test, y_train, y_test
    return X_train, X_test, y_train


def load_datasets(refine_dir: str | Path, variant: str) -> tuple[pd.DataFrame, ...]:
    """Load the original raw pickle artifacts.

    Args:
        refine_dir: Root of the preprocessed artifacts.
        variant: Feature variant, either clean or noise.

    Returns:
        Training features, training targets, and test features, in that order.
    """
    raw_dir = Path(refine_dir) / variant / "raw"
    return tuple(
        pd.read_pickle(raw_dir / name)
        for name in ("X_train_df.pkl", "y_train_df.pkl", "X_test_df.pkl")
    )


def main(args: argparse.Namespace) -> None:
    """Run training or model-selection experiments for both variants.

    Args:
        args: Arguments returned by parser().

    Note:
        Final model composition remains fixed. Experiment results are logged
        and do not silently change the final training recipe.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    set_seeds(args.seed)
    models = build_models(args.seed, include_experiment=args.mode == "experiment")
    scaler = StandardScaler() if args.scaler == "standard" else MinMaxScaler()
    for variant in ("noise", "clean"):
        datasets = load_datasets(args.refine_dir, variant)
        if args.mode == "experiment":
            X_train, X_test, y_train, y_test = make_datasets(
                datasets, scaler, "test", args.seed
            )
            estimators = [models[name] for name in EXPERIMENT_MODELS]
            stacking = STACKING(
                X_train, X_test, y_train, y_test, estimators,
                len(estimators), args.seed, "test", n_folds=args.n_cv,
            )
            stacking.run_level0()
            stacking.run_level1()
            LOGGER.info("%s model scores: %s", variant, stacking.scores)
            LOGGER.info(
                "%s selected models: %s",
                variant,
                stacking.best_n_ml[:stacking.final_select_n].tolist(),
            )
            continue

        X_train, X_test, y_train = make_datasets(datasets, scaler, "real", args.seed)
        names = TRAIN_MODELS[variant]
        estimators = [models[name] for name in names]
        output = Path(args.model_dir) / variant
        output.mkdir(parents=True, exist_ok=True)
        marker = output / ".training"
        marker.write_text("Training has not completed.\n", encoding="utf-8")
        stacking = STACKING(
            X_train, X_test, y_train, None, estimators,
            len(estimators), args.seed, "real", n_folds=args.n_cv,
        )
        stacking.run_level0(save_path=output / "level0")
        prediction = stacking.run_level1(save=True, save_path=output / "level1")

        # Pair inference input with the scaler actually used for training.
        np.save(output / "X_test_df.npy", X_test)
        manifest = {
            "model_names": list(names),
            "n_folds": args.n_cv,
            "seed": args.seed,
            "scaler": args.scaler,
            "target_columns": y_train.columns.tolist(),
        }
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        marker.unlink()
        LOGGER.info("%s prediction preview:\n%s", variant, prediction.round(3)[:5])


if __name__ == "__main__":
    main(parser())
