"""Validation, deterministic execution and failure-safe local writes."""
from __future__ import annotations

import logging
import math
import numbers
import os
import random
import shutil
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def positive_int(value: int, name: str, allow_zero: bool = False) -> int:
    """Validate counts without accepting booleans or truncating floats."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, not {value!r}.")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return int(value)


def validate_seed(seed: int) -> int:
    """Validate the common Python/NumPy seed range."""
    seed = positive_int(seed, "seed", allow_zero=True)
    if seed >= 2**32:
        raise ValueError("seed must be smaller than 2**32.")
    return seed


def normalize_ids(values: Iterable[object], name: str = "ID", unique: bool = False) -> list[str]:
    """Convert scalar IDs without disguising missing values as strings.

    Literal strings such as 'NA' and 'NULL' remain valid IDs. Whitespace-only,
    missing, boolean and nonscalar IDs are rejected; meaningful whitespace is
    not stripped from other IDs. Numeric IDs use their ordinary string form.
    """
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of scalar IDs.")
    result = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} contains a boolean ID.")
        if isinstance(value, str):
            item = value
        elif isinstance(value, numbers.Real) and math.isfinite(value):
            item = str(value)
        else:
            raise ValueError(f"{name} contains a missing or unsupported ID: {value!r}")
        if not item.strip() or "\x00" in item:
            raise ValueError(f"{name} contains a blank or NUL-containing ID.")
        result.append(item)
    if unique and len(set(result)) != len(result):
        raise ValueError(f"{name} contains duplicate IDs after conversion.")
    return result


def seed_everything(seed: int, use_torch: bool = False, deterministic: bool = False) -> None:
    """Seed RNGs; strict PyTorch determinism is explicit, not a silent change.

    Worker-count changes, library versions and hardware can still change
    results. Set PYTHONHASHSEED before starting Python for Gensim hashes.
    """
    seed = validate_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if use_torch:
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(deterministic)


def resolve_device(device: str) -> str:
    """Resolve auto to CUDA/CPU and reject unavailable explicit devices."""
    import torch
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    parsed = torch.device(device)
    if parsed.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable.")
        if parsed.index is not None and parsed.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA index is unavailable: {parsed.index}")
    if parsed.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable.")
    return str(parsed)


def configure_logging(verbose: bool = False) -> None:
    """Configure concise command-line progress messages."""
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")


@contextmanager
def atomic_path(path: Path, overwrite: bool = True) -> Iterator[Path]:
    """Stage a file beside its destination and publish only on success.

    A hard-link commit enforces no-overwrite without a check-then-rename race.
    The destination and temporary file therefore must be on one filesystem.
    Existing destination contents survive exceptions inside the context.
    """
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (not overwrite or not path.is_file()):
        raise FileExistsError(f"Output already exists or is not a file: {path}")
    descriptor, name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=path.suffix, dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_output_dir(path: Path, overwrite: bool = False) -> Path:
    """Validate an output location without deleting any existing contents."""
    path = Path(path).expanduser().resolve()
    if path.exists() and not path.is_dir():
        raise ValueError(f"Output path is not a directory: {path}")
    if path.is_dir() and any(path.iterdir()) and not overwrite:
        raise ValueError(f"Output directory is not empty: {path}; use a new directory or --overwrite.")
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def staged_run(path: Path, overwrite: bool = False) -> Iterator[Path]:
    """Publish a complete run; ordinary failures retain the previous run.

    Replacing a directory uses a backup/rename sequence, not a portable atomic
    multi-directory transaction. A process/power failure may leave a backup.
    Concurrent writers to the same run directory are unsupported.
    """
    path = Path(path).expanduser().resolve()
    if path.exists() and not path.is_dir():
        raise ValueError(f"Output is not a directory: {path}")
    if path.is_dir() and any(path.iterdir()):
        if not overwrite:
            raise ValueError(f"Output directory is not empty: {path}; use --overwrite explicitly.")
        allowed = {"embeddings.npz", "metadata.json", "deepwalk.model", "graphsage.pt", "graphsage_pyg.pt"}
        if not (path / "embeddings.npz").is_file() or any(
            p.is_dir() or p.is_symlink() or (p.name not in allowed and not p.name.startswith("deepwalk.model."))
            for p in path.iterdir()
        ):
            raise ValueError("--overwrite only replaces a recognized model run without unrelated files.")
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{path.name}-staging-", dir=path.parent))
    backup: Path | None = None
    try:
        yield stage
        if path.exists():
            if any(path.iterdir()) and not overwrite:
                raise FileExistsError(f"Output appeared while training: {path}")
            backup = Path(tempfile.mkdtemp(prefix=f".{path.name}-backup-", dir=path.parent))
            backup.rmdir()
            os.replace(path, backup)
        try:
            os.replace(stage, path)
        except BaseException:
            if backup is not None:
                os.replace(backup, path)
                backup = None
            raise
        if backup is not None:
            try:
                shutil.rmtree(backup)
            except OSError as error:
                logging.getLogger(__name__).warning("Run published; backup cleanup failed at %s: %s", backup, error)
            backup = None
    finally:
        if stage.exists():
            shutil.rmtree(stage)
