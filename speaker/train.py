#!/usr/bin/env python3
"""Train the model that is actually present in the supplied notebook."""

from __future__ import annotations

import argparse
import importlib.metadata
import math
from pathlib import Path
import platform
import sys
from typing import Any

from src.config import DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, DEFAULT_LEARNING_RATE, DEFAULT_MAX_LENGTH, SCHEMA_VERSION


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI without importing PyTorch or Transformers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory created by preprocess.py.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New or empty checkpoint directory.")
    parser.add_argument("--pretrained-model", help="Override the model ID/local directory stored at preprocessing.")
    parser.add_argument("--revision", help="Override the stored Hugging Face revision.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--seed", type=int, help="Default: the seed stored by preprocess.py.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-dir", type=str)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--model-output", choices=("classifier", "notebook-pooling"), default="classifier")
    parser.add_argument("--allow-nondeterministic", action="store_true", help="Explicitly disable strict deterministic algorithm requirements.")
    return parser


def _model_source(args: argparse.Namespace, preprocessing: dict[str, Any]) -> tuple[str, str | None]:
    """Choose a model without inheriting another repository's revision."""
    stored_model = preprocessing.get("pretrained_model")
    chosen_model = stored_model if args.pretrained_model is None else args.pretrained_model
    if not isinstance(chosen_model, str) or not chosen_model.strip():
        raise ValueError("A nonempty pretrained model ID or local directory is required.")
    changed_model = chosen_model != stored_model
    revision = args.revision if args.revision is not None else (None if changed_model else preprocessing.get("revision"))
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        raise ValueError("revision must be a nonempty string when supplied.")
    local_candidate = Path(chosen_model).expanduser()
    if local_candidate.is_dir():
        chosen_model = str(local_candidate.resolve())
    return chosen_model, revision


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Train, save the best micro-F1 checkpoint and revalidate it.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Final best-checkpoint metrics and location.
    """
    for name in ("batch_size", "epochs", "max_length"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name.replace('_', '-')} must be positive.")
    if isinstance(args.num_workers, bool) or not isinstance(args.num_workers, int) or args.num_workers < 0:
        raise ValueError("num-workers cannot be negative.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning-rate must be a finite positive number.")

    from src.artifacts import validate_preprocessed, write_manifest
    from src.checkpoint import load_json, restore_state, save_json, save_model_state, save_training_assets
    from src.io_utils import check_new_output_dir, ensure_new_output_dir
    from src.utils import require_ml_dependencies, resolve_device, seed_everything, seed_worker

    source_dir = args.data_dir.expanduser().resolve()
    # Validate hashes, source-row membership and group overlap before optional
    # ML imports or downloads. No unchecked split CSV enters training.
    data = validate_preprocessed(source_dir)
    preprocessing = data["config"]
    classes = data["classes"]
    if len(classes) < 2:
        raise ValueError("Classification requires at least two distinct target classes.")
    train_text = data["train"]["PP_SEN"].tolist()
    train_labels = data["train"]["labels"].tolist()
    val_text = data["validation"]["PP_SEN"].tolist()
    val_labels = data["validation"]["labels"].tolist()
    pretrained_model, revision = _model_source(args, preprocessing)
    seed = args.seed if args.seed is not None else preprocessing["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between zero and 2**32 - 1.")
    input_paths = [source_dir]
    if Path(pretrained_model).is_dir():
        input_paths.append(Path(pretrained_model))
    check_new_output_dir(args.output_dir, input_paths=input_paths)
    if preprocessing["split_strategy"] == "row":
        print(
            "Warning: this run uses the explicitly requested legacy row split. "
            "Dialogue overlap is retained in data_provenance.json; this is not a held-out-dialogue evaluation.",
            file=sys.stderr,
        )
    require_ml_dependencies()

    import torch
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from src.datasets import SpeakerDataset
    from src.engine import fit, validate
    from src.model import BertPoolingCLS

    determinism = seed_everything(seed, deterministic=not args.allow_nondeterministic)
    device = resolve_device(args.device)
    model_options: dict[str, Any] = {"local_files_only": args.local_files_only, "trust_remote_code": False}
    if args.cache_dir is not None:
        model_options["cache_dir"] = args.cache_dir
    if revision is not None:
        model_options["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model, **model_options)
    if tokenizer.sep_token != preprocessing.get("sep_token"):
        raise ValueError("The tokenizer separator differs from preprocessing.json; preprocess with the same tokenizer.")
    if tokenizer.pad_token_id is None:
        raise ValueError("The tokenizer has no pad token required by padding='max_length'.")
    if args.max_length < tokenizer.num_special_tokens_to_add(pair=False):
        raise ValueError("max-length is smaller than the tokenizer's required special-token count.")
    model_limit = getattr(tokenizer, "model_max_length", None)
    if isinstance(model_limit, int) and model_limit < 1_000_000 and args.max_length > model_limit:
        raise ValueError(f"max-length exceeds tokenizer.model_max_length ({model_limit}).")
    model = BertPoolingCLS(
        num_labels=len(classes),
        pretrained_model=pretrained_model,
        model_output=args.model_output,
        revision=revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    ).to(device)
    position_limit = getattr(model.bert.config, "max_position_embeddings", None)
    if isinstance(position_limit, int) and position_limit > 0 and args.max_length > position_limit:
        raise ValueError(f"max-length exceeds the backbone position limit ({position_limit}).")
    embeddings = model.bert.get_input_embeddings()
    vocabulary_limit = getattr(embeddings, "num_embeddings", None)
    if isinstance(vocabulary_limit, int) and len(tokenizer) > vocabulary_limit:
        raise ValueError("Tokenizer vocabulary exceeds the backbone embeddings; automatic model resizing is not performed.")
    if args.model_output == "notebook-pooling":
        print(
            "Warning: notebook-pooling reproduces the source's embedding return; "
            "the classifier receives no loss gradient and predictions may be outside label IDs.",
            file=sys.stderr,
        )
    train_generator = torch.Generator().manual_seed(seed)
    validation_seed = (seed + 1) % 2**32
    validation_generator = torch.Generator().manual_seed(validation_seed)
    train_loader = DataLoader(
        SpeakerDataset(train_text, tokenizer, args.max_length, train_labels),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=train_generator,
    )
    val_loader = DataLoader(
        SpeakerDataset(val_text, tokenizer, args.max_length, val_labels),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=validation_generator,
    )
    optimizer = AdamW(
        model.parameters(), betas=(0.9, 0.999), eps=1e-6,
        weight_decay=0.1, lr=args.learning_rate,
    )
    output_dir = ensure_new_output_dir(args.output_dir, input_paths=input_paths)
    versions = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "numpy", "pandas", "scikit-learn")}
    training_config = {
        "schema_version": SCHEMA_VERSION,
        "pretrained_model": pretrained_model,
        "revision": revision,
        "resolved_backbone_commit": getattr(model.bert.config, "_commit_hash", None),
        "num_labels": len(classes),
        "model_output": args.model_output,
        "pooling": "mean_all_positions_including_padding",
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "optimizer": {"name": "AdamW", "betas": [0.9, 0.999], "eps": 1e-6, "weight_decay": 0.1},
        "loss": "CrossEntropyLoss",
        "label_smoothing": 0.0,
        "scheduler": None,
        "seed": seed,
        "device": str(device),
        "num_workers": args.num_workers,
        "validation_loader_seed": validation_seed,
        "determinism": determinism,
        "python_version": platform.python_version(),
        "pytorch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "versions": versions,
        "train_rows": len(train_text),
        "validation_rows": len(val_text),
    }
    save_training_assets(output_dir, model, tokenizer, classes, preprocessing, training_config)
    save_json(output_dir / "data_provenance.json", {
        "schema_version": SCHEMA_VERSION,
        "preprocessing_manifest": data["manifest"],
        "preprocessing_report": load_json(source_dir / "preprocessing_report.json"),
        "split_report": data["split_report"],
    })

    def save_best(current_model: Any, epoch: int, score: float) -> None:
        save_model_state(current_model, output_dir)
        save_json(output_dir / "best_checkpoint.json", {"epoch": epoch, "val_micro_f1": score})

    history, best_epoch, best_score = fit(model, optimizer, train_loader, val_loader, device, args.epochs, save_best)
    save_json(output_dir / "history.json", history)
    restore_state(model, output_dir)
    final_loss, final_score = validate(model, val_loader, device)
    summary = {
        "best_epoch": best_epoch,
        "best_micro_f1": best_score,
        "restored_validation_loss": final_loss,
        "restored_validation_micro_f1": final_score,
        "checkpoint_dir": str(output_dir),
    }
    save_json(output_dir / "metrics.json", summary)
    # This final marker is written only after the best weights were restored
    # and validated successfully. External inference rejects partial runs.
    write_manifest(output_dir, kind="checkpoint")
    print(f"Saved best checkpoint: {output_dir}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and report actionable runtime errors."""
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
