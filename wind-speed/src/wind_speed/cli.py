"""Command-line entry points for training, inference, and notebook analysis."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .analysis import analyze_training_data
from .artifacts import load_artifact, save_artifact
from .config import TrainConfig
from .io import check_outputs, ensure_distinct_paths, make_submission, read_csv, write_csv, write_json
from .pipeline import train_pipeline
from .preprocessing import encode_features, fit_time_encoder, validate_features
from .splits import parse_timestamps, validate_future_input


def train_main(argv: list[str] | None = None) -> int:
    """Train a safe stack or explicitly request notebook compatibility."""
    parser = argparse.ArgumentParser(description="Train fold-local wind-speed stacking with auditable splits.")
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--metrics-path", type=Path)
    parser.add_argument("--test-csv", type=Path)
    parser.add_argument("--sample-submission-csv", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--best-n", "--best_n", dest="best_n", type=int, default=3)
    parser.add_argument("--scaler", choices=["standard", "minmax", "robust"], default="standard")
    parser.add_argument("--cv", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, help="Defaults: safe=1, notebook=-1; fold/model loops remain sequential.")
    parser.add_argument("--protocol", choices=["safe", "notebook"], default="safe")
    parser.add_argument("--split", choices=["random", "time"], default="random")
    parser.add_argument("--time-column", help="Separate full ISO timestamp column required for --split time.")
    parser.add_argument("--gap-groups", type=int, default=0, help="Gap in distinct timestamp groups, not rows/hours.")
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--predict-batch-size", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(message)s")
    optional_inputs = [args.test_csv, args.sample_submission_csv, args.output_csv]
    if any(path is not None for path in optional_inputs) and not all(
        path is not None for path in optional_inputs
    ):
        parser.error("--test-csv, --sample-submission-csv, and --output-csv must be provided together.")
    metrics_path = args.metrics_path or args.model_path.with_suffix(".metrics.json")
    try:
        n_jobs = args.n_jobs if args.n_jobs is not None else (1 if args.protocol == "safe" else -1)
        config = TrainConfig(
            best_n=args.best_n, scaler=args.scaler, cv=args.cv, seed=args.seed, n_jobs=n_jobs,
            protocol=args.protocol, split=args.split, time_column=args.time_column,
            gap_groups=args.gap_groups, holdout_fraction=args.holdout_fraction,
            predict_batch_size=args.predict_batch_size,
        )
        config.validate()
        inputs = [args.train_csv]
        outputs = [args.model_path, metrics_path]
        if args.test_csv is not None:
            inputs.extend([args.test_csv, args.sample_submission_csv])
            outputs.append(args.output_csv)
        ensure_distinct_paths(inputs, outputs)
        check_outputs(outputs, overwrite=args.overwrite)
        train = read_csv(args.train_csv)
        test = template = None
        if args.test_csv is not None:
            test = read_csv(args.test_csv)
            template = read_csv(args.sample_submission_csv)
            # Check all submission inputs before the expensive fitting step.
            make_submission(test, template, np.zeros(len(test)))
            batch = config.predict_batch_size or len(test)
            for start in range(0, len(test), batch):
                validate_features(test.iloc[start:start + batch])
            if config.protocol == "notebook":
                encode_features(test, fit_time_encoder(train))
            if config.split == "time":
                cutoff = parse_timestamps(train, config.time_column).max().isoformat()
                validate_future_input(test, {"split_audit": {
                    "strategy": "time", "time_column": config.time_column, "training_cutoff": cutoff,
                }})
        artifact, metrics = train_pipeline(train, config)
        submission = None
        if test is not None:
            submission = make_submission(test, template, artifact.predict(test))
        save_artifact(artifact, args.model_path, overwrite=args.overwrite)
        write_json(metrics, metrics_path, overwrite=args.overwrite)
        if submission is not None:
            write_csv(submission, args.output_csv, overwrite=args.overwrite)
        print(json.dumps({
            "model_path": str(args.model_path),
            "metrics_path": str(metrics_path),
            "output_csv": str(args.output_csv) if args.output_csv is not None else None,
            "protocol": config.protocol,
            "split": config.split,
            "validation_selected_models_mae": metrics.get("validation_selected_models_mae"),
            "notebook_validation_all_models_mae": metrics.get("validation_all_models_mae"),
            "selected_model_names": metrics["selected_model_names"],
        }, ensure_ascii=False, indent=2))
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    return 0


def inference_main(argv: list[str] | None = None) -> int:
    """Load the saved preprocessing and fold models to create a submission."""
    parser = argparse.ArgumentParser(description="Predict with a saved wind-speed stack.")
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--test-csv", required=True, type=Path)
    parser.add_argument("--sample-submission-csv", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--predict-batch-size", type=int)
    parser.add_argument("--allow-version-mismatch", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        ensure_distinct_paths(
            [args.model_path, args.test_csv, args.sample_submission_csv], [args.output_csv]
        )
        check_outputs([args.output_csv], overwrite=args.overwrite)
        test = read_csv(args.test_csv)
        template = read_csv(args.sample_submission_csv)
        make_submission(test, template, np.zeros(len(test)))
        artifact = load_artifact(args.model_path, allow_version_mismatch=args.allow_version_mismatch)
        submission = make_submission(test, template, artifact.predict(test, batch_size=args.predict_batch_size))
        write_csv(submission, args.output_csv, overwrite=args.overwrite)
        print(f"Wrote {len(submission)} rows to {args.output_csv}")
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    return 0


def analyze_main(argv: list[str] | None = None) -> int:
    """Export the original notebook's basic data inspection and histograms."""
    parser = argparse.ArgumentParser(description="Inspect training data and plot raw/log wind speeds.")
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--font-family")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        ensure_distinct_paths(
            [args.train_csv],
            [args.output_dir / name for name in ("train_info.txt", "train_head.csv", "target_histograms.png")],
        )
        outputs = analyze_training_data(read_csv(args.train_csv), args.output_dir, args.font_family, overwrite=args.overwrite)
        for path in outputs:
            print(path)
    except (ValueError, TypeError, OSError, ImportError) as exc:
        parser.error(str(exc))
    return 0
