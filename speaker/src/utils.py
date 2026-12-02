"""Runtime configuration without import-time model downloads or GPU changes."""

from __future__ import annotations

import importlib
import os
import random
from typing import Any


def require_ml_dependencies() -> None:
    """Check the optional training dependencies before importing model modules.

    Raises:
        RuntimeError: A required package is missing or cannot be imported.
    """
    for name in ("numpy", "pandas", "sklearn", "torch", "transformers"):
        try:
            importlib.import_module(name)
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                f"Cannot import {name}. Install the training dependencies with "
                "`python -m pip install -r requirements.txt`. "
                f"Original error: {exc}"
            ) from exc


def seed_everything(seed: int, deterministic: bool = True) -> dict[str, Any]:
    """Seed RNGs and optionally require deterministic PyTorch algorithms.

    Args:
        seed: Integer between zero and 2**32 - 1.
        deterministic: Enable strict deterministic algorithms. Unsupported
            operations raise rather than silently running nondeterministically.

    Returns:
        Effective runtime settings for training_config.json.

    Raises:
        ValueError: Options or an existing cuBLAS workspace setting are invalid.
        RuntimeError: Strict CUDA determinism was requested after an incompatible
            CUDA context had already been initialized.

    Note:
        These settings do not guarantee bitwise equality across devices or
        different library versions. No GPU visibility environment is changed.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1.")
    if not isinstance(deterministic, bool):
        raise ValueError("deterministic must be a boolean.")

    import numpy as np
    import torch

    if deterministic:
        existing_workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if existing_workspace not in {None, ":4096:8", ":16:8"}:
            raise ValueError("Strict determinism requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8.")
        if existing_workspace is None and torch.cuda.is_initialized():
            raise RuntimeError(
                "CUDA was initialized before the deterministic cuBLAS setting. "
                "Restart the process with CUBLAS_WORKSPACE_CONFIG=:4096:8, or explicitly allow nondeterministic execution."
            )
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return {
        "seed": seed,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        # A running interpreter cannot be reseeded for Python hash randomization.
        "python_hash_seed_env": os.environ.get("PYTHONHASHSEED"),
    }


def seed_worker(worker_id: int) -> None:
    """Seed each DataLoader worker from its assigned PyTorch seed.

    Args:
        worker_id: DataLoader worker number; its seed is supplied by PyTorch.
    """
    import numpy as np
    import torch

    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def resolve_device(requested: str) -> Any:
    """Resolve ``auto``, ``cpu`` or ``cuda`` without silently ignoring CUDA.

    Args:
        requested: Device selection from a CLI argument.

    Returns:
        The selected torch.device.

    Raises:
        ValueError: An unsupported or unavailable device was requested.
    """
    import torch

    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but torch.cuda.is_available() is False.")
    name = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    return torch.device("cpu" if name == "auto" else name)
