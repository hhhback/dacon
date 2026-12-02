"""Load fold models and create the original rounded clean/noise ensemble."""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from tqdm import trange

LOGGER = logging.getLogger(__name__)


def _fold_model_paths(directory: Path) -> list[list[Path]]:
    """Resolve model/fold files in the same numeric order as the original.

    Args:
        directory: Level-0 model directory.

    Returns:
        One ordered list of fold files per base estimator. New runs use their
        manifest, so unrelated files and older unused folds are excluded.

    Raises:
        ValueError: No models exist or the legacy model/fold grid is incomplete.
        FileNotFoundError: A fold file required by the manifest is missing.
        RuntimeError: Training has not completed for this variant.
    """
    if (directory.parent / ".training").exists():
        raise RuntimeError(f"Training is incomplete in {directory.parent}")
    manifest_path = directory.parent / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_count = len(manifest["model_names"])
        fold_count = int(manifest["n_folds"])
    else:
        indices = {
            (int(match.group(1)), int(match.group(2)))
            for path in directory.glob("*.pkl")
            if (match := re.fullmatch(r"(\d+)_(\d+)\.pkl", path.name))
        }
        if not indices:
            raise ValueError(f"No fold models found in {directory}")
        model_count = max(model for model, _ in indices) + 1
        fold_count = max(fold for _, fold in indices) + 1
        expected = {
            (model, fold)
            for model in range(model_count)
            for fold in range(fold_count)
        }
        if indices != expected:
            raise ValueError(f"Incomplete model/fold grid in {directory}")
    if model_count < 1 or fold_count < 1:
        raise ValueError(f"Invalid model/fold counts in {manifest_path}")
    paths = [
        [directory / f"{model}_{fold}.pkl" for fold in range(fold_count)]
        for model in range(model_count)
    ]
    for model_paths in paths:
        for path in model_paths:
            if not path.is_file():
                raise FileNotFoundError(path)
    return paths


def _fill_submission(
    submission: pd.DataFrame, prediction: np.ndarray
) -> pd.DataFrame:
    """Fill targets without changing the original positional mapping.

    Args:
        submission: Template with ID first and targets in model output order.
        prediction: Already-rounded predictions with one column per target.

    Returns:
        The supplied template populated with predictions.

    Raises:
        ValueError: The template layout or prediction shape is incompatible.
    """
    if not len(submission.columns) or submission.columns[0] != "ID":
        raise ValueError("The submission template must have ID as its first column.")
    expected_shape = (len(submission), len(submission.columns) - 1)
    if prediction.shape != expected_shape:
        raise ValueError(
            f"Expected predictions of shape {expected_shape}, got {prediction.shape}"
        )
    for index, column in enumerate(submission.columns):
        if column != "ID":
            submission[column] = prediction[:, index - 1]
    return submission


def ensemble_clean_noise(
    clean_path: str | Path, noise_path: str | Path, submission_path: str | Path
) -> pd.DataFrame:
    """Average the two already-rounded CSV predictions and round again.

    Args:
        clean_path: Saved clean-variant submission.
        noise_path: Saved noise-variant submission.
        submission_path: Original sample submission CSV.

    Returns:
        Equal-weight clean/noise ensemble rounded to three decimals.
    """
    clean = pd.read_csv(clean_path)
    noise = pd.read_csv(noise_path)
    submission = pd.read_csv(submission_path)
    for name, frame in (("clean", clean), ("noise", noise)):
        if (
            not frame.columns.equals(submission.columns)
            or not frame["ID"].equals(submission["ID"])
        ):
            raise ValueError(
                f"{name} submission columns or ID order do not match the template."
            )
    ensemble_result = np.mean(
        np.array([clean.iloc[:, 1:].values, noise.iloc[:, 1:].values]), axis=0
    ).round(3)
    return _fill_submission(submission, ensemble_result)


def inference_by_trained_model(
    X_test_path: str | Path,
    level0_save_path: str | Path,
    level1_save_path: str | Path,
    submission_path: str | Path,
) -> pd.DataFrame:
    """Average all base-model/fold predictions and apply the linear meta-model.

    Args:
        X_test_path: Test array scaled exactly as during training.
        level0_save_path: Directory containing base-model pickle files.
        level1_save_path: Directory containing meta_clf.pkl.
        submission_path: Sample submission CSV with ID as the first column.

    Returns:
        A submission whose predictions are rounded to three decimals.
    """
    X_test = np.load(X_test_path, allow_pickle=False)
    model_paths = _fold_model_paths(Path(level0_save_path))
    predictions: list[np.ndarray] = []
    for model_index in trange(len(model_paths)):
        for path in model_paths[model_index]:
            with path.open("rb") as stream:
                model = pickle.load(stream)
            predictions.append(model.predict(X_test))
    meta_X_test = np.stack(predictions).mean(axis=0)
    with (Path(level1_save_path) / "meta_clf.pkl").open("rb") as stream:
        meta_model = pickle.load(stream)
    prediction = meta_model.predict(meta_X_test).round(3)
    submission = pd.read_csv(submission_path)
    return _fill_submission(submission, prediction)


def main(argv: Sequence[str] | None = None) -> None:
    """Generate both component submissions and the final submission.

    Args:
        argv: Argument sequence; defaults to the process command line.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--refine-dir", type=Path, help="Fallback root for legacy model artifacts."
    )
    parser.add_argument("--submission-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    for variant in ("clean", "noise"):
        model_dir = args.model_dir / variant
        test_path = model_dir / "X_test_df.npy"
        if not test_path.is_file():
            if (model_dir / "manifest.json").is_file():
                raise FileNotFoundError(
                    f"Training-paired test array is missing: {test_path}"
                )
            if args.refine_dir is None:
                parser.error("Legacy models require --refine-dir.")
            test_path = args.refine_dir / variant / "scale" / "X_test_df.npy"
        submission = inference_by_trained_model(
            test_path, model_dir / "level0", model_dir / "level1", args.submission_path
        )
        output_dir = args.output_dir / variant
        output_dir.mkdir(parents=True, exist_ok=True)
        submission.to_csv(output_dir / "submission.csv", index=False)
        LOGGER.info("Saved %s submission", variant)

    final = ensemble_clean_noise(
        args.output_dir / "clean" / "submission.csv",
        args.output_dir / "noise" / "submission.csv",
        args.submission_path,
    )
    final_dir = args.output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    final.to_csv(final_dir / "submission.csv", index=False)
    LOGGER.info("Saved final submission: %s", final_dir / "submission.csv")


if __name__ == "__main__":
    main()
