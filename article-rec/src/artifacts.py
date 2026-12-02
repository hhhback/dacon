"""Validated, pickle-free article/vector artifacts with embedded metadata."""
from __future__ import annotations

import json
import logging
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .utils import atomic_path, normalize_ids, positive_int

LOGGER = logging.getLogger(__name__)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Metadata value is not JSON serializable: {type(value).__name__}")


def _serialize(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default)


@dataclass
class EmbeddingTable:
    """Ordered unique IDs and a finite, C-contiguous float32 vector matrix."""
    article_ids: list[str]
    vectors: np.ndarray
    method: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.article_ids = normalize_ids(self.article_ids, "articleID", unique=True)
        array = np.asarray(self.vectors)
        if array.ndim != 2 or min(array.shape) == 0 or array.dtype.kind not in "iuf":
            raise ValueError("vectors must be a nonempty numeric 2D matrix.")
        if len(self.article_ids) != len(array):
            raise ValueError("Article ID count does not match vector rows.")
        limit = np.finfo(np.float32).max
        for offset in range(0, len(array), 4096):
            block = array[offset:offset + 4096]
            if not np.isfinite(block).all() or block.max() > limit or block.min() < -limit:
                raise ValueError("Embedding vectors must be finite and representable as float32.")
        self.vectors = np.ascontiguousarray(array, dtype=np.float32)
        if not isinstance(self.method, str) or not self.method.strip():
            raise ValueError("A nonempty string method is required.")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a JSON object.")
        _serialize(self.metadata)

    def select(self, article_ids: Sequence[str]) -> EmbeddingTable:
        """Select and reorder by explicit ID; never assume catalog row alignment."""
        ids = normalize_ids(article_ids, "candidate articleID", unique=True)
        if not ids:
            raise ValueError("At least one candidate article is required.")
        lookup = {item: row for row, item in enumerate(self.article_ids)}
        missing = [item for item in ids if item not in lookup]
        if missing:
            raise ValueError(f"Missing article features for {len(missing)} IDs: {missing[:5]}")
        return EmbeddingTable(ids, self.vectors[[lookup[item] for item in ids]], self.method, dict(self.metadata))


def save_embeddings(table: EmbeddingTable, output_dir: Path) -> Path:
    """Commit the canonical NPZ and derived JSON using per-file atomic writes.

    Embedded NPZ metadata is authoritative. The two files are not a single
    filesystem transaction; the training CLI stages the entire run directory.
    A standalone sidecar failure is reported even if its NPZ was committed.
    """
    table.__post_init__()  # Detect caller mutations before serializing anything.
    output_dir = Path(output_dir).expanduser().resolve()
    payload = {"schema_version": 1, "method": table.method,
               "num_articles": len(table.article_ids), "embedding_dim": int(table.vectors.shape[1]),
               "metadata": table.metadata}
    serialized = _serialize(payload)
    final_path = output_dir / "embeddings.npz"
    with atomic_path(final_path) as temporary:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, article_ids=np.asarray(table.article_ids, dtype=str),
                                vectors=table.vectors, metadata_json=np.asarray(serialized))
    try:
        with atomic_path(output_dir / "metadata.json") as temporary:
            temporary.write_text(serialized + "\n", encoding="utf-8")
    except OSError as error:
        raise OSError(f"NPZ committed at {final_path}, but metadata.json could not be committed.") from error
    return final_path


def load_embeddings(path: Path) -> EmbeddingTable:
    """Read schema 1, including v1 artifacts; reject malformed structures."""
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / "embeddings.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Embedding artifact does not exist: {path}")
    try:
        with np.load(path, allow_pickle=False) as stored:
            required = {"article_ids", "vectors", "metadata_json"}
            if not required.issubset(stored.files):
                raise ValueError("Missing required NPZ arrays.")
            ids, encoded = stored["article_ids"], stored["metadata_json"]
            if ids.ndim != 1 or ids.dtype.kind != "U":
                raise ValueError("article_ids must be a one-dimensional Unicode array.")
            if encoded.ndim != 0 or encoded.dtype.kind != "U":
                raise ValueError("metadata_json must be one Unicode scalar.")
            payload = json.loads(encoded.item())
            if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
                raise ValueError("Unsupported or malformed artifact schema.")
            count = positive_int(payload.get("num_articles"), "num_articles")
            dimension = positive_int(payload.get("embedding_dim"), "embedding_dim")
            if not isinstance(payload.get("metadata"), dict):
                raise ValueError("Artifact metadata must be an object.")
            table = EmbeddingTable(ids.tolist(), stored["vectors"], payload.get("method"), payload["metadata"])
            if table.vectors.shape != (count, dimension):
                raise ValueError("Artifact dimensions disagree with metadata.")
    except (ValueError, TypeError, KeyError, EOFError, zipfile.BadZipFile, AttributeError) as error:
        raise ValueError(f"Invalid embedding artifact {path.name}: {error}") from error
    sidecar = path.parent / "metadata.json"
    if sidecar.is_file():
        try:
            if json.loads(sidecar.read_text(encoding="utf-8")) != payload:
                LOGGER.warning("metadata.json differs from the artifact; using embedded NPZ metadata.")
        except (OSError, ValueError):
            LOGGER.warning("metadata.json is unreadable; using embedded NPZ metadata.")
    return table
