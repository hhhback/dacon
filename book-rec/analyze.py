#!/usr/bin/env python3
"""Run the supplied book recommendation notebook's preparation and EDA."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from book_rec.analysis import build_report
from book_rec.io import (
    check_output_paths,
    input_metadata,
    read_csv,
    verify_input_unchanged,
    write_outputs,
)
from book_rec.preprocess import prepare_data


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line interface without reading any data."""
    parser = argparse.ArgumentParser(description="Prepare and analyze book train/test CSV files.")
    parser.add_argument("--train-csv", type=Path, required=True, help="Training CSV path")
    parser.add_argument("--test-csv", type=Path, required=True, help="Test CSV path")
    parser.add_argument("--output-parquet", type=Path, required=True, help="Merged Parquet output path")
    parser.add_argument("--report-json", type=Path, required=True, help="EDA JSON output path")
    parser.add_argument("--encoding", default="utf-8", help="Input CSV encoding (default: utf-8)")
    parser.add_argument(
        "--id-dtype", choices=("infer", "string"), default="infer",
        help="ID dtype: pandas inference, or explicit strings to retain leading zeros (default: infer)",
    )
    parser.add_argument(
        "--hash-inputs", action="store_true",
        help="Record input SHA-256; reads each input once more with a bounded buffer",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs")
    return parser


def runtime_versions() -> dict[str, str]:
    """Record versions that can affect CSV inference, statistics and Parquet."""
    versions = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "pyarrow"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def main(argv: list[str] | None = None) -> int:
    """Load, prepare, analyze and export data; return a shell exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.train_csv = args.train_csv.expanduser()
        args.test_csv = args.test_csv.expanduser()
        args.output_parquet = args.output_parquet.expanduser()
        args.report_json = args.report_json.expanduser()
        check_output_paths(
            [args.train_csv, args.test_csv], [args.output_parquet, args.report_json], args.overwrite
        )
        sources = {"train": args.train_csv, "test": args.test_csv}
        recorded_inputs = {
            name: input_metadata(path, hash_input=args.hash_inputs) for name, path in sources.items()
        }
        prepared = prepare_data(
            read_csv(args.train_csv, args.encoding, args.id_dtype),
            read_csv(args.test_csv, args.encoding, args.id_dtype),
        )
        for name, path in sources.items():
            verify_input_unchanged(path, recorded_inputs[name])
        report = build_report(prepared)
        report["input_files"] = recorded_inputs
        report["reproducibility"] = {
            "workflow_version": "2",
            "versions": runtime_versions(),
            "options": {"encoding": args.encoding, "id_dtype": args.id_dtype, "hash_inputs": args.hash_inputs},
            "random_operations": False,
            "temporal_split": "not-applicable: source notebook has no model or explicit time-axis split",
        }
        if prepared.dropped_test_columns:
            print(
                "Note: test-only columns are excluded from total, matching the notebook: "
                + ", ".join(prepared.dropped_test_columns),
                file=sys.stderr,
            )
        write_outputs(
            prepared.total, report, args.output_parquet, args.report_json,
            input_paths=list(sources.values()), overwrite=args.overwrite,
        )
    except MemoryError:
        parser.exit(2, "error: Insufficient memory. This workflow loads both CSVs and the merged table in memory.\n")
    except (OSError, ValueError, ImportError, TypeError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"Saved Parquet: {args.output_parquet}", file=sys.stderr)
    print(f"Saved report: {args.report_json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
