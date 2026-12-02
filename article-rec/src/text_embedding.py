"""MiniLM extraction preserving unmasked token mean and original batch order."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from .artifacts import EmbeddingTable
from .utils import normalize_ids, positive_int, resolve_device, seed_everything, validate_seed

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TextConfig:
    """Executed notebook defaults; revision optionally pins Hugging Face weights."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 64
    num_workers: int = 4
    max_length: int = 512
    device: str = "auto"
    text_columns: tuple[str, ...] | None = None
    local_files_only: bool = False
    seed: int = 22
    revision: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a nonempty string.")
        for name in ("batch_size", "max_length"):
            object.__setattr__(self, name, positive_int(getattr(self, name), name))
        object.__setattr__(self, "num_workers", positive_int(self.num_workers, "num_workers", allow_zero=True))
        object.__setattr__(self, "seed", validate_seed(self.seed))
        if self.text_columns is not None and (
            isinstance(self.text_columns, str) or not self.text_columns
        ):
            raise ValueError("text_columns must be a nonempty sequence of column names.")
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision.strip()):
            raise ValueError("revision must be a nonempty branch, tag or commit when provided.")


class TextDataset:
    """Map-style text dataset with no import-time PyTorch requirement."""

    def __init__(self, texts: Sequence[str]) -> None:
        self.texts = texts

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> str:
        return self.texts[index]


def _join_values(values: Iterable[Any]) -> str:
    fields: list[str] = []
    for value in values:
        if isinstance(value, str):
            fields.append(value)
        elif pd.api.types.is_scalar(value) and pd.isna(value):
            fields.append("")
        else:
            raise TypeError("Text fields must contain strings or missing values; select string --text-columns.")
    return " ".join(fields).strip()


def join_strings(row: pd.Series) -> str:
    """Compatibility helper: missing -> '', single separator, then outer strip."""
    return _join_values(row)


def build_text_features(articles: pd.DataFrame, columns: Sequence[str] | None = None) -> list[str]:
    """Join all columns except the first, including author IDs, as in the source.

    Explicit ordered columns are opt-in. Tuple iteration avoids a pandas Series
    allocation per article without changing missing-value or spacing behavior.
    """
    if not articles.columns.is_unique:
        raise ValueError("Article column names must be unique.")
    if "articleID" not in articles:
        raise ValueError("Article table must contain articleID.")
    normalize_ids(articles["articleID"], name="articleID", unique=True)
    if isinstance(columns, str):
        raise ValueError("columns must be a sequence, not a single string.")
    selected = list(articles.columns[1:]) if columns is None else list(columns)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select at least one text column, without duplicates.")
    missing = set(selected).difference(articles.columns)
    if missing:
        raise ValueError(f"Article table is missing text columns: {sorted(missing)}")
    return [_join_values(row) for row in articles.loc[:, selected].itertuples(index=False, name=None)]


def get_embeddings(
    dataloader: Iterable[Sequence[str]], model: Any, tokenizer: Any,
    device: str, max_length: int = 512, *, total_rows: int | None = None,
) -> np.ndarray:
    """Fill one output matrix using the original unmasked token mean.

    Args:
        dataloader: Ordered, non-dropping text batches.
        model: Encoder on the requested device; switched to eval mode here.
        tokenizer: Matching tokenizer.
        device: PyTorch device string.
        max_length: Original token truncation limit, normally 512.
        total_rows: Corpus size; inferred from dataloader.dataset when omitted.

    Returns:
        Unnormalized float32 article vectors, including padded token positions.
    """
    max_length = positive_int(max_length, "max_length")
    if total_rows is None:
        dataset = getattr(dataloader, "dataset", None)
        if dataset is None:
            raise ValueError("total_rows is required for an iterable without a dataset.")
        total_rows = len(dataset)
    total_rows = positive_int(total_rows, "total_rows")
    import torch

    model.eval()
    result: np.ndarray | None = None
    cursor = 0
    with torch.inference_mode():
        for batch in dataloader:
            if isinstance(batch, (str, bytes)):
                raise ValueError("A batch must be a sequence of complete article strings.")
            texts = list(batch)
            if not texts or any(not isinstance(text, str) for text in texts):
                raise ValueError("The encoder needs a nonempty batch of article strings.")
            inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            outputs = model(**{key: value.to(device) for key, value in inputs.items()})
            vectors = outputs.last_hidden_state.mean(dim=1).float().cpu().numpy()
            if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] == 0:
                raise ValueError("Encoder output must contain one nonempty vector per article.")
            if not np.isfinite(vectors).all():
                raise FloatingPointError("Text encoder produced NaN or infinite vectors.")
            if result is None:
                result = np.empty((total_rows, vectors.shape[1]), dtype=np.float32)
            if vectors.shape[1] != result.shape[1] or cursor + len(vectors) > total_rows:
                raise ValueError("Encoder dimensions or row count changed between batches.")
            result[cursor:cursor + len(vectors)] = vectors
            cursor += len(vectors)
    if result is None or cursor != total_rows:
        raise ValueError(f"Encoder produced {cursor} rows; expected {total_rows}. Check drop_last/sampling.")
    return result


def fit_text(articles: pd.DataFrame, model_dir: Path, config: TextConfig) -> EmbeddingTable:
    """Extract pretrained features without fine-tuning or duplicate weight storage."""
    if articles.empty:
        raise ValueError("Text embedding requires at least one article.")
    text_columns = list(articles.columns[1:]) if config.text_columns is None else list(config.text_columns)
    corpus = build_text_features(articles, text_columns)
    article_ids = normalize_ids(articles["articleID"], name="articleID", unique=True)
    try:
        from torch.utils.data import DataLoader
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError("Text extraction requires torch and transformers; see README.") from exc
    seed_everything(config.seed, use_torch=True)
    device = resolve_device(config.device)
    model_name = str(Path(config.model_name).expanduser()) if config.model_name.startswith("~") else config.model_name
    options = {"local_files_only": config.local_files_only}
    if config.revision is not None:
        options["revision"] = config.revision
    tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
    model = AutoModel.from_pretrained(model_name, **options).to(device)
    loader = DataLoader(TextDataset(corpus), batch_size=config.batch_size, shuffle=False,
                        drop_last=False, num_workers=config.num_workers)
    vectors = get_embeddings(loader, model, tokenizer, device, config.max_length, total_rows=len(corpus))
    Path(model_dir).expanduser().mkdir(parents=True, exist_ok=True)
    return EmbeddingTable(article_ids, vectors, "text", {
        "source_notebook": "text_embedding_recomm.ipynb", "config": asdict(config),
        "effective_text_columns": text_columns,
        "model_revision_requested": config.revision,
        "model_revision_resolved": getattr(model.config, "_commit_hash", None),
        "tokenizer_revision_resolved": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        "pooling": "last_hidden_state.mean(dim=1), including padding positions",
        "padding": "longest sequence in each batch", "l2_normalized": False,
        "fine_tuned": False, "retrieval_metric": "l2", "article_order": "input table row order",
    })
