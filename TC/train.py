"""Train TC stacking with fold-local preprocessing, or explicit legacy replay."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.artifacts import save_artifacts
from src.cli import add_training_arguments, config_from_args
from src.data import read_csv
from src.pipeline import TCPipeline
from src.utils import configure_logging, sha256_file


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line interface with original notebook defaults."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--train-csv", required=True, type=Path, help="Training CSV containing ID and target.")
    parser.add_argument("--output-dir", required=True, type=Path, help="New or empty model output directory.")
    add_training_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Validate paths, fit a configured pipeline, and persist all fold models."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging()
    try:
        if args.output_dir.is_symlink() or (args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir()))):
            raise FileExistsError(f"Use a new or empty --output-dir: {args.output_dir}")
        config = config_from_args(args)
        input_digest = sha256_file(args.train_csv)
        frame = read_csv(
            args.train_csv, id_column=config.id_column,
            group_column=config.group_column, encoding=args.encoding,
        )
        if sha256_file(args.train_csv) != input_digest:
            raise ValueError("Training CSV changed while reading; retry with an immutable input.")
        pipeline = TCPipeline(config).fit(frame)
        report = save_artifacts(
            pipeline, args.output_dir, train_csv=args.train_csv, expected_train_sha256=input_digest
        )
    except (ValueError, TypeError, OSError, ImportError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    logging.getLogger(__name__).info(
        "Training complete: %s; rows=%d; CV mode=%s; fold models=%d",
        args.output_dir, report["rows_used"], config.cv_mode, report["fold_model_count"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
