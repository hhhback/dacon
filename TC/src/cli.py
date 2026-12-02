"""Shared training arguments for the training and nested-evaluation CLIs."""

from __future__ import annotations

import argparse

from .config import TrainingConfig


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    """Add one consistent set of feature, model and CV configuration options."""
    parser.add_argument("--variant", choices=["feature-engineering", "baseline"], default="feature-engineering")
    parser.add_argument("--cv-mode", choices=["fold-local", "legacy"], default="fold-local",
                        help="fold-local fits preprocessing within CV; legacy is replay only.")
    parser.add_argument("--seed", type=int, default=None, help="Default: FE=42, baseline=811.")
    parser.add_argument("--cv", type=int, default=10, help="Inner folds used to train the stacking meta model.")
    parser.add_argument("--scaler", choices=["standard", "minmax", "robust"], default="standard",
                        help="robust retains the original MinMaxScaler alias.")
    parser.add_argument("--n-jobs", type=int, default=1, help="Model workers; 1 is the reproducible default.")
    parser.add_argument("--selection-iterations", type=int, default=1000, help="FE: selector fits PER training fold.")
    parser.add_argument("--selection-sample-size", type=int, default=20)
    parser.add_argument("--selection-top-k", type=int, default=100)
    parser.add_argument("--selection-seed", type=int, default=42, help="Sampling seed, independent of --seed.")
    parser.add_argument("--keep-max-target", action="store_true",
                        help="Disable baseline's target-maximum filtering; useful for constant targets.")
    parser.add_argument("--group-column", default=None,
                        help="Entity/composition column for GroupKFold; excluded from model features.")
    parser.add_argument("--id-column", default="ID")
    parser.add_argument("--target-column", default="critical_temp")
    parser.add_argument("--encoding", default="utf-8")


def config_from_args(args: argparse.Namespace) -> TrainingConfig:
    """Create a validated configuration without passing file paths into models."""
    return TrainingConfig(
        variant=args.variant, cv_mode=args.cv_mode, seed=args.seed, cv=args.cv,
        scaler=args.scaler, n_jobs=args.n_jobs,
        selection_iterations=args.selection_iterations,
        selection_sample_size=args.selection_sample_size,
        selection_top_k=args.selection_top_k,
        selection_seed=args.selection_seed,
        filter_max_target=not args.keep_max_target,
        group_column=args.group_column,
        id_column=args.id_column, target_column=args.target_column,
    )
