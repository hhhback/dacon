"""Portable state-dict checkpoints with local backbone/tokenizer metadata."""

from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path
import pickle
import tempfile
from typing import Any

from .config import SCHEMA_VERSION


def load_json(path: str | Path) -> Any:
    """Read UTF-8 JSON with the path retained in parse failures."""
    from .io_utils import read_json

    return read_json(path)


def save_json(path: str | Path, value: Any) -> None:
    """Atomically write JSON without allowing nonstandard NaN values."""
    from .io_utils import write_json

    write_json(path, value)


def load_classes(path: str | Path) -> list[str | int | float | bool]:
    """Validate the JSON equivalent of LabelEncoder.classes_.

    Args:
        path: labels.json containing the ordered ``classes`` array.

    Returns:
        Unique, non-null class values in their original encoded order.
    """
    from .artifacts import validate_classes

    document = load_json(path)
    if not isinstance(document, dict):
        raise ValueError(f"{path} must contain a classes object.")
    return validate_classes(document.get("classes"))


def save_model_state(model: Any, directory: str | Path) -> None:
    """Save only CPU state tensors, never a pickled full model object."""
    import torch

    path = Path(directory) / "model_state.pt"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".model_state.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temporary)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def save_training_assets(
    directory: str | Path,
    model: Any,
    tokenizer: Any,
    classes: list[Any],
    preprocessing: dict[str, Any],
    training_config: dict[str, Any],
) -> None:
    """Save everything required to reconstruct the model without a download."""
    directory = Path(directory)
    model.bert.config.save_pretrained(directory / "backbone")
    tokenizer.save_pretrained(directory / "tokenizer")
    save_json(directory / "labels.json", {"classes": classes})
    save_json(directory / "preprocessing.json", preprocessing)
    save_json(directory / "training_config.json", training_config)


def restore_state(model: Any, directory: str | Path) -> None:
    """Restore in-process best weights through the restricted tensor loader.

    This helper intentionally does not require a completed-run manifest because
    train.py restores its best weights before finalization. External consumers
    must call load_checkpoint, which verifies the manifest before loading.
    """
    import torch

    path = Path(directory) / "model_state.pt"
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Cannot load restricted checkpoint weights from {path}: {exc}") from exc
    if not isinstance(state, Mapping) or not state:
        raise ValueError("model_state.pt must contain a nonempty tensor state dictionary.")
    for name, tensor in state.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError("Every state-dictionary entry must map a string key to a tensor.")
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Checkpoint tensor {name} contains non-finite values.")
    model.load_state_dict(state, strict=True)


def read_checkpoint_metadata(directory: str | Path) -> dict[str, Any]:
    """Verify completed checkpoint files and semantics without ML imports.

    Args:
        directory: A complete v2 checkpoint created by train.py.

    Returns:
        Verified manifest, ordered classes, preprocessing and training metadata.

    Raises:
        ValueError: The checkpoint is incomplete, changed, incompatible or has
            inconsistent metadata. V1 artifacts must be regenerated with v2.
    """
    from .artifacts import validate_preprocessing_config, verify_manifest

    directory = Path(directory).expanduser().resolve()
    manifest = verify_manifest(directory, expected_kind="checkpoint")
    required = (
        "model_state.pt", "backbone/config.json", "tokenizer/tokenizer_config.json",
        "labels.json", "preprocessing.json", "training_config.json",
        "best_checkpoint.json", "history.json", "metrics.json", "data_provenance.json",
    )
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise ValueError(f"Checkpoint is incomplete; required files are missing: {missing}.")
    classes = load_classes(directory / "labels.json")
    preprocessing = validate_preprocessing_config(load_json(directory / "preprocessing.json"))
    training_config = load_json(directory / "training_config.json")
    if not isinstance(training_config, dict) or type(training_config.get("schema_version")) is not int or training_config["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported checkpoint schema. Retrain with v2; v1 artifacts are not upgraded implicitly.")
    model_name = training_config.get("pretrained_model")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("The checkpoint must record its pretrained model ID or path.")
    revision = training_config.get("revision")
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        raise ValueError("The checkpoint revision must be null or a nonempty string.")
    class_count = training_config.get("num_labels")
    if isinstance(class_count, bool) or not isinstance(class_count, int) or class_count < 2 or class_count != len(classes):
        raise ValueError("The checkpoint num_labels must match at least two saved label classes.")
    for field in ("max_length", "batch_size", "epochs"):
        value = training_config.get(field)
        if type(value) is not int or value < 1:
            raise ValueError(f"The checkpoint {field} must be a positive integer.")
    workers = training_config.get("num_workers")
    if type(workers) is not int or workers < 0:
        raise ValueError("The checkpoint num_workers must be a nonnegative integer.")
    rate = training_config.get("learning_rate")
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("The checkpoint learning_rate must be a finite positive number.")
    if training_config.get("model_output") not in {"classifier", "notebook-pooling"}:
        raise ValueError("The checkpoint model_output must be explicitly recorded.")
    if training_config.get("pooling") != "mean_all_positions_including_padding":
        raise ValueError("Unsupported checkpoint pooling method.")
    seed = training_config.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("The checkpoint seed must be an integer in [0, 2**32 - 1].")
    return {"manifest": manifest, "classes": classes, "preprocessing": preprocessing, "training": training_config}


def load_checkpoint(directory: str | Path, device: Any) -> tuple[Any, Any, list[Any], dict[str, Any], dict[str, Any]]:
    """Restore the backbone config, tokenizer, label mapping and best weights.

    Args:
        directory: Checkpoint directory produced by train.py.
        device: Device onto which to move the restored model.

    Returns:
        Model, tokenizer, ordered classes, preprocessing metadata and training
        metadata. Every Hugging Face read is local_files_only=True.
    """
    directory = Path(directory).expanduser().resolve()
    metadata = read_checkpoint_metadata(directory)
    classes = metadata["classes"]
    preprocessing = metadata["preprocessing"]
    training_config = metadata["training"]

    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from .model import BertPoolingCLS

    config = AutoConfig.from_pretrained(directory / "backbone", local_files_only=True, trust_remote_code=False)
    backbone = AutoModel.from_config(config, trust_remote_code=False)
    model = BertPoolingCLS(
        num_labels=len(classes),
        backbone=backbone,
        model_output=training_config["model_output"],
    )
    restore_state(model, directory)
    tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer", local_files_only=True, trust_remote_code=False)
    if tokenizer.sep_token != preprocessing.get("sep_token"):
        raise ValueError("The saved tokenizer separator does not match preprocessing metadata.")
    model.to(device)
    model.eval()
    return model, tokenizer, classes, preprocessing, training_config
