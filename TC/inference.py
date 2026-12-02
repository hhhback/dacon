"""Load a TC fold ensemble and generate an ID-aligned submission CSV."""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
from pathlib import Path

from src.artifacts import load_artifacts
from src.data import make_submission, read_csv
from src.utils import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """Create the inference CLI; training configuration comes from the model."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model-dir", required=True, type=Path, help="Directory created by train.py.")
    parser.add_argument("--test-csv", required=True, type=Path)
    parser.add_argument("--sample-submission", type=Path, default=None, help="Optional template whose ID and column order are retained.")
    parser.add_argument("--output", required=True, type=Path, help="New submission CSV path.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional positive prediction batch size.")
    parser.add_argument("--encoding", default="utf-8")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Load trusted saved preprocessing/models and write submission predictions."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging()
    try:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"Choose a new --output path; existing file is preserved: {args.output}")
        if args.batch_size is not None and args.batch_size < 1:
            raise ValueError("--batch-size must be a positive integer.")
        pipeline = load_artifacts(args.model_dir)
        config = pipeline.config
        test = read_csv(
            args.test_csv, id_column=config.id_column,
            group_column=config.group_column, require_group=False, encoding=args.encoding,
        )
        template = None if args.sample_submission is None else read_csv(args.sample_submission, id_column=config.id_column, encoding=args.encoding)
        predictions = pipeline.predict(test, batch_size=args.batch_size)
        submission = make_submission(
            test, predictions, id_column=config.id_column, target_column=config.target_column, template=template
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=args.output.parent, suffix=".csv.tmp", delete=False) as stream:
                temporary = Path(stream.name)
            submission.to_csv(temporary, index=False, encoding=args.encoding)
            # link() publishes a complete file and refuses to replace a path
            # another process created after the initial existence check.
            os.link(temporary, args.output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    except (ValueError, TypeError, OSError, ImportError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    logging.getLogger(__name__).info("Submission written: %s (%d rows)", args.output, len(submission))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
