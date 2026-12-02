#!/usr/bin/env python3
"""Prepare speaker text and a reproducible dialogue-disjoint holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from src.config import (
    DEFAULT_MODEL, DEFAULT_SEED, DEFAULT_SPLIT_CANDIDATES, DEFAULT_SPLIT_STRATEGY,
    DEFAULT_VALIDATION_SIZE, NORMALIZATION_NAME, SCHEMA_VERSION,
)


def build_parser() -> argparse.ArgumentParser:
    """Build a lightweight CLI; --help never needs ML dependencies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True, help="New or empty output directory.")
    parser.add_argument("--pretrained-model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", help="Model/tokenizer commit hash for a fixed remote revision.")
    parser.add_argument("--sep-token", help="Explicit separator; avoids tokenizer lookup/download.")
    parser.add_argument("--validation-size", type=float, default=DEFAULT_VALIDATION_SIZE,
                        help="Group fraction in group mode; row fraction in legacy row mode.")
    parser.add_argument("--split-strategy", choices=("group", "row"), default=DEFAULT_SPLIT_STRATEGY,
                        help="group prevents dialogue overlap; row reproduces the original split.")
    parser.add_argument("--split-candidates", type=int, default=DEFAULT_SPLIT_CANDIDATES,
                        help="Bounded deterministic group candidates, 1..10000 (default 128).")
    parser.add_argument("--exclude-dialogue-id", action="store_true",
                        help="Keep dialogue grouping but omit the final separator and ID from model text.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--encoding", default="utf-8-sig", help="Raw input encoding; generated CSVs use UTF-8.")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    return parser


def run(args: argparse.Namespace) -> dict[str, object]:
    """Generate validated, versioned data artifacts without partial publication."""
    import importlib.metadata

    from src.artifacts import validate_preprocessed, validate_preprocessing_config, write_manifest
    from src.io_utils import (
        check_new_output_dir, read_input_csv, read_row_identity, sha256_file,
        staged_output_dir, write_json,
    )
    from src.preprocessing import encode_labels, preprocess_frame, split_prepared
    from src.splitting import audit_split, dialogue_groups, split_grouped

    input_paths = [args.train_csv] + ([args.test_csv] if args.test_csv is not None else [])
    output = check_new_output_dir(args.output_dir, input_paths)
    for path in input_paths:
        if not path.expanduser().is_file():
            raise ValueError(f"Input CSV is missing: {path}")
    input_hashes = [sha256_file(path.expanduser()) for path in input_paths]
    raw_train = read_input_csv(args.train_csv, args.encoding)
    raw_test = read_input_csv(args.test_csv, args.encoding) if args.test_csv is not None else None
    groups = dialogue_groups(raw_train)
    read_row_identity(args.train_csv, args.encoding)  # validate optional raw train IDs
    test_identity = read_row_identity(args.test_csv, args.encoding) if args.test_csv is not None else None
    if raw_test is not None:
        dialogue_groups(raw_test)  # no missing or ambiguous dialogue identifiers
    config = {
        "schema_version": SCHEMA_VERSION,
        "pretrained_model": args.pretrained_model,
        "revision": args.revision,
        "sep_token": args.sep_token if args.sep_token is not None else "tokenizer_lookup_pending",
        "validation_size": args.validation_size,
        "seed": args.seed,
        "normalization": NORMALIZATION_NAME,
        "include_dialogue_id": not args.exclude_dialogue_id,
        "split_strategy": args.split_strategy,
        "split_candidates": args.split_candidates,
        "test_rows": len(raw_test) if raw_test is not None else None,
    }
    validate_preprocessing_config(config)  # fail bad options before a remote lookup
    if args.sep_token is None:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ValueError(
                "Automatic separator lookup requires transformers. Install requirements.txt "
                "or pass --sep-token '</s>' for offline preprocessing of the original model."
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(
            args.pretrained_model, revision=args.revision,
            cache_dir=str(args.cache_dir) if args.cache_dir else None,
            local_files_only=args.local_files_only, trust_remote_code=False,
        )
        config["sep_token"] = tokenizer.sep_token
    validate_preprocessing_config(config)
    prepared = preprocess_frame(raw_train, config["sep_token"], require_target=True,
                                include_dialogue_id=config["include_dialogue_id"])
    full_train, classes = encode_labels(prepared)
    if len(classes) < 2:
        raise ValueError("Classification requires at least two target classes.")
    if args.split_strategy == "group":
        training, validation, indices, split_report = split_grouped(
            full_train, groups, args.validation_size, args.seed, args.split_candidates,
        )
    else:
        training, validation, indices = split_prepared(full_train, args.validation_size, args.seed)
        split_report = audit_split(full_train, groups, indices, require_disjoint=False)
        split_report.update({
            "strategy": "row", "algorithm": "original_stratified_train_test_split",
            "seed": args.seed, "requested_validation_fraction": args.validation_size,
            "requested_fraction_unit": "rows", "row_order": "original_train_test_split_return_order",
        })
        print(
            f"Legacy row split: {split_report['group_overlap_count']} Dialogue_ID groups overlap. "
            "This is an original-code comparison, not dialogue-disjoint evaluation.", file=sys.stderr,
        )
    test = preprocess_frame(raw_test, config["sep_token"], include_dialogue_id=config["include_dialogue_id"]) if raw_test is not None else None
    if test_identity is not None and test_identity["count"] != len(test):
        raise ValueError("CSV parsing and row identity count disagree.")
    summary = {
        "rows": {"full_train": len(full_train), "train": len(training), "validation": len(validation),
                 "test": len(test) if test is not None else None},
        "class_count": len(classes),
        "split_strategy": args.split_strategy,
        "group_overlap_count": split_report["group_overlap_count"],
        "actual_validation_row_fraction": split_report["actual_validation_row_fraction"],
        "inputs": [{"name": path.name, "sha256": digest} for path, digest in zip(input_paths, input_hashes)],
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn")},
        "python_version": sys.version.split()[0],
    }
    with staged_output_dir(output, input_paths) as staging:
        full_train.to_csv(staging / "train_full.csv", index=False, encoding="utf-8")
        training.to_csv(staging / "train.csv", index=False, encoding="utf-8")
        validation.to_csv(staging / "validation.csv", index=False, encoding="utf-8")
        if test is not None:
            test.to_csv(staging / "test.csv", index=False, encoding="utf-8")
            write_json(staging / "test_rows.json", test_identity)
        write_json(staging / "labels.json", {"classes": classes})
        write_json(staging / "preprocessing.json", config)
        write_json(staging / "split_indices.json", indices)
        write_json(staging / "group_ids.json", {"groups": groups})
        write_json(staging / "split_report.json", split_report)
        write_json(staging / "preprocessing_report.json", summary)
        if input_hashes != [sha256_file(path.expanduser()) for path in input_paths]:
            raise ValueError("An input CSV changed while preprocessing; retry from stable inputs.")
        write_manifest(staging, "preprocessed")
        validate_preprocessed(staging)
    return {"output_dir": str(output), **summary}


def main(argv: Sequence[str] | None = None) -> int:
    """Run preprocessing and report actionable input/dependency errors."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run(args)
    except ImportError as exc:
        parser.exit(2, f"error: Missing dependency ({exc}). Install requirements-preprocess.txt.\n")
    except (ValueError, OSError, TypeError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
