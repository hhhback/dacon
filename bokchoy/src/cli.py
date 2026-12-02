"""Command-line entry points with explicit filesystem paths."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .config import EXPERIMENTS, make_config


def _csv_list(value: str) -> list[str]:
    values = [part.strip() for part in value.split(",")]
    if not all(values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Use unique comma-separated names")
    return values


def _fold_list(value: str) -> list[int]:
    try:
        values = [int(part) for part in _csv_list(value)]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Fold IDs must be comma-separated integers") from exc
    if len(set(values)) != len(values) or min(values) < 0:
        raise argparse.ArgumentTypeError("Use unique nonnegative fold IDs")
    return values


def train_main(argv: list[str] | None = None) -> int:
    """Parse training arguments and execute the selected notebook preset."""
    parser = argparse.ArgumentParser(description="Train a reusable bokchoy notebook experiment")
    parser.add_argument("--experiment", choices=EXPERIMENTS, default=None)
    parser.add_argument("--protocol", choices=["temporal", "legacy"], help="Default temporal: train-only preprocessing, chronological validation and past windows")
    parser.add_argument("--config", type=Path, help="JSON preset overrides; CLI arguments take precedence")
    parser.add_argument("--train-input-dir", type=Path, required=True)
    parser.add_argument("--train-target-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New or empty artifact directory")
    parser.add_argument("--weather-csv", type=Path)
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--model", choices=["conv1d", "textcnn1d", "textcnn2d", "bilstm", "stacking", "neighbors"])
    parser.add_argument("--models", dest="model_names", type=_csv_list, help="Stacking candidates; default is all 28 source models")
    parser.add_argument("--scaler", choices=["none", "standard", "minmax", "robust"])
    parser.add_argument("--scaling-scope", choices=["train", "fold"])
    parser.add_argument("--missing", choices=["bfill", "ffill", "interpolate"])
    parser.add_argument("--feature-policy", choices=["float", "numeric"])
    parser.add_argument("--feature-columns", type=_csv_list)
    parser.add_argument("--window-layout", choices=["notebook", "channels"])
    parser.add_argument("--window-scope", choices=["case", "fold"])
    parser.add_argument("--target-transform", choices=["identity", "log1p"])
    parser.add_argument("--target-clip", choices=["both", "lower"])
    parser.add_argument("--cv-mode", choices=["temporal", "case", "kfold"])
    for name in ("epochs", "batch-size", "seed", "folds", "validation-cases", "patience",
                 "samples-per-day", "window-width", "best-n", "n-jobs", "decay-steps",
                 "neighbor-k", "neighbor-drop-top", "temporal-folds", "inner-folds", "gap-days",
                 "sample-period-minutes", "forecast-horizon-days", "weather-lag-days", "max-tensor-mb"):
        parser.add_argument(f"--{name}", type=int)
    for name in ("learning-rate", "input-iqr", "target-iqr", "target-outlier-iqr"):
        parser.add_argument(f"--{name}", type=float)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--purge-overlap", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--allow-positional-schema", action="store_true", default=None)
    parser.add_argument("--refit-full", action=argparse.BooleanOptionalAction, default=None, help="Temporal: fit a deployment model on all data after independent evaluation")
    parser.add_argument("--print-config", action="store_true", help="Validate and display resolved settings without training")
    args = parser.parse_args(argv)
    try:
        values = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
        if not isinstance(values, dict):
            raise ValueError("Config must be a JSON object")
        experiment = args.experiment or values.get("experiment", "dl")
        if args.experiment is not None and "experiment" in values and values["experiment"] != experiment:
            raise ValueError("--experiment conflicts with the JSON preset; choose one preset")
        non_config = {"config", "train_input_dir", "train_target_dir", "output_dir", "weather_csv", "encoding", "print_config"}
        values.update({key: value for key, value in vars(args).items() if key not in non_config and value is not None})
        values["experiment"] = experiment
        cfg = make_config(experiment, values)
        if cfg.protocol == "temporal" and any(getattr(args, key) is not None for key in ("folds", "validation_cases", "patience")):
            raise ValueError("--folds, --validation-cases and --patience control legacy training; temporal mode uses --temporal-folds, --inner-folds and fixed --epochs")
        if args.print_config:
            print(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2))
            return 0
        from .pipeline import train
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        manifest = train(cfg, args.train_input_dir, args.train_target_dir, args.output_dir,
                         weather_csv=args.weather_csv, encoding=args.encoding)
        print(json.dumps({"artifact_dir": str(args.output_dir), "experiment": cfg.experiment,
                          "features": len(manifest["feature_names"]), "training_rows": manifest["training_rows"]}, ensure_ascii=False))
        return 0
    except (ValueError, OSError, ImportError, MemoryError, FloatingPointError) as exc:
        parser.error(str(exc))
    return 2


def inference_main(argv: list[str] | None = None) -> int:
    """Run standalone inference with the exact fitted preprocessing state."""
    parser = argparse.ArgumentParser(description="Predict from a trusted bokchoy artifact directory")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--test-input-dir", type=Path, required=True)
    parser.add_argument("--template-dir", type=Path, required=True, help="Sample submission or test_target CSVs; rate values are ignored")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weather-csv", type=Path)
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--folds", dest="fold_ids", type=_fold_list, help="Saved fold IDs; temporal default is deployment model, legacy default all folds")
    parser.add_argument("--allow-historical-inference", action="store_true", help="Explicitly allow target dates at/before training cutoff; output is not a future evaluation")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args(argv)
    try:
        from .pipeline import predict
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        paths = predict(args.artifact_dir, args.test_input_dir, args.template_dir, args.output_dir,
                        weather_csv=args.weather_csv, fold_ids=args.fold_ids, batch_size=args.batch_size,
                        encoding=args.encoding, allow_historical_inference=args.allow_historical_inference)
        print(json.dumps({"files": [str(path) for path in paths]}, ensure_ascii=False))
        return 0
    except (ValueError, OSError, ImportError, MemoryError, FloatingPointError) as exc:
        parser.error(str(exc))
    return 2
