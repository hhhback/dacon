"""Seed management, logging and small reproducibility helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np


def set_seeds(seed: int) -> None:
    """Seed Python and NumPy without pretending to reset process hash state.

    Args:
        seed: Seed used for Python, NumPy, and estimator construction.

    Notes:
        PYTHONHASHSEED is chosen at interpreter startup. This function does not
        overwrite it; its actual configured value is recorded with artifacts.
    """
    random.seed(seed)
    np.random.seed(seed)


def configure_logging() -> None:
    """Enable concise progress logs without hiding library warnings."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def dependency_versions() -> dict[str, str | None]:
    """Collect versions needed to reproduce the saved model environment."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "lightgbm", "threadpoolctl"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def runtime_details() -> dict[str, Any]:
    """Record nonsecret environment details relevant to numerical repeatability."""
    from threadpoolctl import threadpool_info

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_implementation": platform.python_implementation(),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "threadpools": [
            {key: pool.get(key) for key in ("user_api", "internal_api", "version", "num_threads")}
            for pool in threadpool_info()
        ],
    }


def sha256_file(path: str | Path) -> str:
    """Hash a file incrementally without loading the entire input into RAM.

    Args:
        path: Existing file.

    Returns:
        SHA-256 hexadecimal digest.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    """Write readable strict JSON; NaN and infinity are not accepted."""
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def available_column_name(base: str, existing: Any) -> str:
    """Allocate a diagnostic column without overwriting ID, target or group."""
    occupied = set(existing)
    name = base
    counter = 1
    while name in occupied:
        name = f"{base}_{counter}"
        counter += 1
    return name
