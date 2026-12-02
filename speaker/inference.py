#!/usr/bin/env python3
"""Restore a verified checkpoint and create a strictly aligned submission."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.config import DEFAULT_BATCH_SIZE


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI without importing optional model packages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--test-csv", type=Path, help="Raw test CSV with utterance, speaker and dialogue fields.")
    inputs.add_argument("--data-dir", type=Path, help="Verified v2 processed directory containing test.csv.")
    parser.add_argument("--sample-submission", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True, help="New filename; existing files are never overwritten.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--encoding", default="utf-8-sig", help="Raw CSV/template/output encoding; processed files are UTF-8.")
    parser.add_argument("--allow-positional-submission", action="store_true",
                        help="Explicitly use row position when an ID column is absent; mismatched IDs still fail.")
    parser.add_argument("--allow-nondeterministic", action="store_true",
                        help="Disable strict deterministic algorithms for this inference process.")
    return parser


def _load_inference_data(args: argparse.Namespace, preprocessing: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    """Load text with the checkpoint's exact feature policy and retain row identity."""
    from src.artifacts import validate_preprocessing_config, verify_manifest
    from src.io_utils import read_input_csv, read_json, read_row_identity, validate_row_identity
    from src.preprocessing import preprocess_frame
    from src.splitting import dialogue_groups

    if args.test_csv is not None:
        raw = read_input_csv(args.test_csv, args.encoding)
        dialogue_groups(raw)  # no ambiguous/missing identifiers in v2 inputs
        processed = preprocess_frame(raw, preprocessing["sep_token"], require_target=False,
                                     include_dialogue_id=preprocessing["include_dialogue_id"])
        identity = read_row_identity(args.test_csv, args.encoding)
    else:
        verify_manifest(args.data_dir, "preprocessed")
        metadata = validate_preprocessing_config(read_json(args.data_dir / "preprocessing.json"))
        for field in ("sep_token", "normalization", "include_dialogue_id"):
            if metadata[field] != preprocessing[field]:
                raise ValueError(f"Test preprocessing differs from checkpoint: {field}.")
        if metadata["test_rows"] is None:
            raise ValueError("The processed directory has no test data; supply --test-csv instead.")
        processed = read_input_csv(args.data_dir / "test.csv")
        identity = validate_row_identity(read_json(args.data_dir / "test_rows.json"))
        if len(processed) != metadata["test_rows"]:
            raise ValueError("Processed test count differs from preprocessing metadata.")
    if processed.empty or list(processed.columns) != ["PP_SEN"]:
        raise ValueError("Processed test must be nonempty and contain only PP_SEN.")
    sentences = processed["PP_SEN"].tolist()
    if any(not isinstance(value, str) for value in sentences) or identity["count"] != len(sentences):
        raise ValueError("Test text values or row identity count are invalid.")
    return sentences, identity


def run(args: argparse.Namespace) -> Path:
    """Verify artifacts/IDs before model loading and atomically publish predictions."""
    from src.checkpoint import load_checkpoint, read_checkpoint_metadata
    from src.io_utils import ensure_output_file, sha256_file, write_csv_exclusive
    from src.submission import build_submission, validate_submission_input
    from src.utils import require_ml_dependencies, resolve_device, seed_everything, seed_worker

    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("batch-size must be positive and num-workers nonnegative.")
    metadata = read_checkpoint_metadata(args.checkpoint_dir)
    input_paths = [args.sample_submission, args.checkpoint_dir]
    input_paths.append(args.test_csv if args.test_csv is not None else args.data_dir)
    output_path = ensure_output_file(args.output_csv, input_paths)
    watched = [args.sample_submission]
    watched.append(args.test_csv if args.test_csv is not None else args.data_dir / "artifact_manifest.json")
    input_hashes = [sha256_file(path.expanduser()) for path in watched]
    sentences, identity = _load_inference_data(args, metadata["preprocessing"])
    validate_submission_input(args.sample_submission, identity, args.encoding, args.allow_positional_submission)
    require_ml_dependencies()

    import torch
    from torch.utils.data import DataLoader

    from src.datasets import SpeakerDataset
    from src.engine import predict

    seed = metadata["training"]["seed"]
    seed_everything(seed, deterministic=not args.allow_nondeterministic)
    device = resolve_device(args.device)
    model, tokenizer, classes, _, training = load_checkpoint(args.checkpoint_dir, device)
    loader = DataLoader(
        SpeakerDataset(sentences, tokenizer, training["max_length"]),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        worker_init_fn=seed_worker, generator=torch.Generator().manual_seed((seed + 2) % 2**32),
    )
    predictions = predict(model, loader, device, len(classes))
    if input_hashes != [sha256_file(path.expanduser()) for path in watched]:
        raise ValueError("Input data/template changed during inference; no submission was written.")
    submission = build_submission(
        args.sample_submission, predictions, classes, identity,
        args.encoding, args.allow_positional_submission,
    )
    write_csv_exclusive(submission, output_path, args.encoding)
    print(f"Saved {len(submission)} aligned predictions: {output_path}", flush=True)
    return output_path


def main(argv: list[str] | None = None) -> int:
    """Report input/dependency/runtime errors without import-time side effects."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except ImportError as exc:
        parser.exit(2, f"error: {exc}. Install dependencies with `python -m pip install -r requirements.txt`.\n")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
