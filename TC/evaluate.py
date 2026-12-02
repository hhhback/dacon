"""Evaluate the complete TC stack on outer held-out folds (nested CV)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.artifacts import artifact_directory
from src.cli import add_training_arguments, config_from_args
from src.data import read_csv
from src.evaluation import evaluate_nested_cv
from src.utils import configure_logging, sha256_file, write_json


def build_parser() -> argparse.ArgumentParser:
    """Expose external evaluation folds independently of inner stacking folds."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="New or empty evaluation directory.")
    parser.add_argument("--outer-cv", type=int, default=5, help="Held-out evaluation folds for the complete stack.")
    add_training_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run nested evaluation and publish its predictions/report together."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging()
    try:
        if args.output_dir.is_symlink() or (args.output_dir.exists() and (
            not args.output_dir.is_dir() or any(args.output_dir.iterdir())
        )):
            raise FileExistsError(f"Use a new or empty --output-dir: {args.output_dir}")
        config = config_from_args(args)
        if config.cv_mode != "fold-local":
            raise ValueError("evaluate.py requires --cv-mode fold-local.")
        input_digest = sha256_file(args.train_csv)
        frame = read_csv(
            args.train_csv, id_column=config.id_column,
            group_column=config.group_column, encoding=args.encoding,
        )
        if sha256_file(args.train_csv) != input_digest:
            raise ValueError("Training CSV changed while reading.")
        result = evaluate_nested_cv(frame, config, outer_cv=args.outer_cv)
        if sha256_file(args.train_csv) != input_digest:
            raise ValueError("Training CSV changed during evaluation; no results were saved.")
        result.report["training_input"] = {"filename": args.train_csv.name, "sha256": input_digest}
        with artifact_directory(args.output_dir) as staging:
            result.predictions.to_csv(staging / "outer_predictions.csv", index=False)
            write_json(staging / "evaluation_report.json", result.report)
            manifest = {
                "evaluation_schema_version": 1,
                "files": {
                    name: sha256_file(staging / name)
                    for name in ("outer_predictions.csv", "evaluation_report.json")
                },
            }
            write_json(staging / "manifest.json", manifest)
    except (ValueError, TypeError, OSError, ImportError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    logging.getLogger(__name__).info(
        "Nested evaluation complete: %s; rows=%d; MAE=%s; NMAE=%s",
        args.output_dir, result.report["rows_evaluated"],
        result.report["metrics"]["mae"], result.report["metrics"]["nmae"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
