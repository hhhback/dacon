"""Exact retrieval with bounded NumPy working memory and streamed user means."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .artifacts import EmbeddingTable
from .data import require_columns
from .utils import normalize_ids, positive_int

LOGGER = logging.getLogger(__name__)
_HISTORY_BLOCK_SIZE = 4096  # Working-memory limit, independent of model/search parameters.


@dataclass(frozen=True)
class SearchConfig:
    """Final submission defaults; candidate blocking affects only NumPy memory."""

    top_k: int = 5
    candidate_k: int = 50
    metric: str = "l2"
    backend: str = "faiss"
    exclude_seen: bool = False
    allow_short: bool = False
    query_batch_size: int = 256
    candidate_block_size: int = 4096

    def __post_init__(self) -> None:
        for name in ("top_k", "candidate_k", "query_batch_size", "candidate_block_size"):
            positive_int(getattr(self, name), name)
        if self.candidate_k < self.top_k:
            raise ValueError("Require top_k <= candidate_k.")
        if self.metric not in {"l2", "cosine"} or self.backend not in {"faiss", "numpy"}:
            raise ValueError("Use metric l2/cosine and backend faiss/numpy.")
        if not isinstance(self.exclude_seen, bool) or not isinstance(self.allow_short, bool):
            raise ValueError("exclude_seen and allow_short must be booleans.")


def _matrix(values: np.ndarray, name: str, allow_empty: bool = False) -> np.ndarray:
    """Validate real values before/after the source's float32 conversion."""
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] == 0 or (not allow_empty and not len(array)):
        raise ValueError(f"{name} must be a nonempty-width 2D matrix.")
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain finite real numeric values.")
    for start in range(0, len(array), _HISTORY_BLOCK_SIZE):
        if not np.isfinite(array[start : start + _HISTORY_BLOCK_SIZE]).all():
            raise ValueError(f"{name} must contain finite real numeric values.")
    try:
        with np.errstate(over="raise", invalid="raise"):
            array = np.ascontiguousarray(array, dtype=np.float32)
    except FloatingPointError as error:
        raise ValueError(f"{name} cannot be represented as finite float32 values.") from error
    return array


def _norms(vectors: np.ndarray, block_size: int) -> np.ndarray:
    """Calculate norms without float32 square overflow or a full float64 copy."""
    result = np.empty(len(vectors), dtype=np.float64)
    for start in range(0, len(vectors), block_size):
        block = vectors[start : start + block_size].astype(np.float64)
        np.square(block, out=block)
        result[start : start + len(block)] = np.sqrt(block.sum(axis=1))
    return result


def _normalize(vectors: np.ndarray, block_size: int) -> np.ndarray:
    """Normalize nonzero vectors safely; cosine similarity of a zero vector is 0."""
    result = np.zeros_like(vectors)
    norms = _norms(vectors, block_size)
    for start in range(0, len(vectors), block_size):
        stop = start + block_size
        denominator = norms[start:stop, None]
        np.divide(vectors[start:stop], denominator, out=result[start:stop], where=denominator > 0)
    return result


def _best(scores: np.ndarray, rows: np.ndarray, k: int, largest: bool) -> tuple[np.ndarray, np.ndarray]:
    """Select by score then ascending row, resolving boundary ties before sorting."""
    keys = -scores if largest else scores
    if len(scores) > k:
        boundary = keys[np.argpartition(keys, k - 1)[k - 1]]
        better = np.flatnonzero(keys < boundary)
        tied = np.flatnonzero(keys == boundary)
        needed = k - len(better)
        if len(tied) > needed:
            tied = tied[np.argpartition(rows[tied], needed - 1)[:needed]]
        selected = np.concatenate([better, tied])
    else:
        selected = np.arange(len(scores))
    selected = selected[np.lexsort((rows[selected], keys[selected]))]
    return scores[selected], rows[selected]


class ExactIndex:
    """FAISS exact search by default; optional blockwise NumPy reference.

    L2 uses raw float32 vectors and returns squared distances. NumPy accumulates
    distances, dot products and norms in float64, avoiding float32 overflow;
    small rounding/ranking differences from FAISS are possible. NumPy ties use
    ascending catalog row and are block-size invariant. FAISS keeps its native
    tie ordering. Neither backend uses approximate search or normalizes L2.
    """

    def __init__(
        self, vectors: np.ndarray, metric: str = "l2", backend: str = "faiss",
        candidate_block_size: int = 4096,
    ) -> None:
        if metric not in {"l2", "cosine"} or backend not in {"faiss", "numpy"}:
            raise ValueError("Unsupported metric or backend.")
        self.block_size = positive_int(candidate_block_size, "candidate_block_size")
        self.vectors = _matrix(vectors, "Index vectors")
        self.metric, self.backend = metric, backend
        self._index = None
        self._norms = _norms(self.vectors, self.block_size) if metric == "cosine" and backend == "numpy" else None
        if backend == "faiss":
            try:
                import faiss
            except ImportError as error:
                raise ImportError("Install faiss-cpu or explicitly choose --search-backend numpy.") from error
            index_class = faiss.IndexFlatL2 if metric == "l2" else faiss.IndexFlatIP
            self._index = index_class(self.vectors.shape[1])
            indexed = self.vectors if metric == "l2" else _normalize(self.vectors, self.block_size)
            self._index.add(indexed)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return scores/rows; cap k to the catalog and never return sentinel IDs."""
        k = min(positive_int(k, "k"), len(self.vectors))
        queries = _matrix(queries, "Queries", allow_empty=True)
        if queries.shape[1] != self.vectors.shape[1]:
            raise ValueError("Query and index dimensions do not match.")
        score_dtype = np.float32 if self.backend == "faiss" else np.float64
        if not len(queries):
            return np.empty((0, k), dtype=score_dtype), np.empty((0, k), dtype=np.int64)
        if self._index is not None:
            if self.metric == "cosine":
                queries = _normalize(queries, self.block_size)
            scores, rows = self._index.search(queries, k)
            if not np.isfinite(scores).all():
                raise FloatingPointError(
                    "FAISS returned non-finite float32 scores; explicitly choose "
                    "--search-backend numpy for float64 exact distance accumulation."
                )
            if ((rows < 0) | (rows >= len(self.vectors))).any():
                raise RuntimeError("FAISS returned invalid neighbor IDs.")
            return scores, rows

        score_rows = np.empty((len(queries), k), dtype=np.float64)
        index_rows = np.empty((len(queries), k), dtype=np.int64)
        for query_index, query in enumerate(queries):
            best_scores, best_rows = np.empty(0), np.empty(0, dtype=np.int64)
            query_norm = _norms(query[None], self.block_size)[0] if self.metric == "cosine" else 0
            for start in range(0, len(self.vectors), self.block_size):
                block = self.vectors[start : start + self.block_size]
                if self.metric == "l2":
                    work = np.subtract(block, query, dtype=np.float64)
                    np.square(work, out=work)
                    scores = work.sum(axis=1)
                else:
                    scores = np.multiply(block, query, dtype=np.float64).sum(axis=1)
                    denominator = self._norms[start : start + len(block)] * query_norm
                    np.divide(scores, denominator, out=scores, where=denominator > 0)
                    scores[denominator == 0] = 0
                rows = np.arange(start, start + len(block), dtype=np.int64)
                scores, rows = _best(scores, rows, k, self.metric == "cosine")
                best_scores, best_rows = _best(
                    np.concatenate([best_scores, scores]), np.concatenate([best_rows, rows]),
                    k, self.metric == "cosine",
                )
            score_rows[query_index], index_rows[query_index] = best_scores, best_rows
        return score_rows, index_rows


def _history_groups(
    history: pd.DataFrame, user_ids: Sequence[str] | None,
) -> tuple[list[str], dict[str, list[str]]]:
    require_columns(history, ["userID", "articleID"], "view log")
    if not history.columns.is_unique:
        raise ValueError("History column names must be unique.")
    history_users = normalize_ids(history["userID"].tolist(), "history userID")
    history_articles = normalize_ids(history["articleID"].tolist(), "history articleID")
    groups: dict[str, list[str]] = {}
    for user, article in zip(history_users, history_articles, strict=True):
        groups.setdefault(user, []).append(article)
    users = sorted(groups) if user_ids is None else normalize_ids(user_ids, "target userID", unique=True)
    if not users:
        raise ValueError("Target users must be nonempty and unique.")
    return users, groups


def _user_vectors(
    users: Sequence[str], groups: dict[str, list[str]], table: EmbeddingTable,
    lookup: dict[str, int],
) -> np.ndarray:
    """Average one batch with bounded gathers and float64 sums; retain duplicates."""
    vectors = np.zeros((len(users), table.vectors.shape[1]), dtype=np.float32)
    empty_users = absent_users = unknown_events = 0
    for index, user in enumerate(users):
        events = groups.get(user, [])
        if table.method == "deepwalk" and not events:
            raise ValueError(f"DeepWalk needs known history for user {user!r}; unknown articles: []")
        absent_users += user not in groups
        total, count = np.zeros(table.vectors.shape[1], dtype=np.float64), 0
        for start in range(0, len(events), _HISTORY_BLOCK_SIZE):
            block = events[start : start + _HISTORY_BLOCK_SIZE]
            unknown = [item for item in block if item not in lookup]
            if table.method == "deepwalk" and unknown:
                raise ValueError(f"DeepWalk needs known history for user {user!r}; unknown articles: {unknown[:5]}")
            unknown_events += len(unknown)
            rows = [lookup[item] for item in block if item in lookup]
            if rows:
                total += table.vectors[rows].sum(axis=0, dtype=np.float64)
                count += len(rows)
        if count:
            vectors[index] = total / count
        else:
            empty_users += 1
    if unknown_events or empty_users:
        LOGGER.warning(
            "Skipped %d unknown history events; %d users have no known viewed articles "
            "(%d absent users), using the original text path's zero vector.",
            unknown_events, empty_users, absent_users,
        )
    return vectors


def build_user_vectors(
    history: pd.DataFrame, table: EmbeddingTable, user_ids: Sequence[str] | None = None,
) -> tuple[list[str], np.ndarray, dict[str, list[str]]]:
    """Compatibility API materializing U×d means; streaming inference avoids it.

    Unknown articles/users raise for DeepWalk. Text skips unknown articles and
    uses zero for no known history; graph user recommendations share that
    explicit extension. Float64 sums reduce overflow; final means stay float32.
    """
    users, groups = _history_groups(history, user_ids)
    lookup = {article: row for row, article in enumerate(table.article_ids)}
    return users, _user_vectors(users, groups, table, lookup), groups


def iter_recommend_users(
    history: pd.DataFrame, table: EmbeddingTable, config: SearchConfig,
    user_ids: Sequence[str] | None = None, candidate_ids: Sequence[str] | None = None,
) -> Iterator[pd.DataFrame]:
    """Yield one query-batch DataFrame without storing U×d queries or all output.

    Histories retain duplicate weighting and use the full vocabulary even with
    a restricted candidate catalog. Optional seen filtering follows the fixed
    candidate search; no backfill is added. Errors can occur after earlier
    batches were yielded, so file writers must publish their output atomically.
    """
    users, histories = _history_groups(history, user_ids)
    candidates = table if candidate_ids is None else table.select(
        normalize_ids(candidate_ids, "candidate articleID", unique=True)
    )
    index = ExactIndex(candidates.vectors, config.metric, config.backend, config.candidate_block_size)
    lookup = {article: row for row, article in enumerate(table.article_ids)}
    for offset in range(0, len(users), config.query_batch_size):
        batch_users = users[offset : offset + config.query_batch_size]
        queries = _user_vectors(batch_users, histories, table, lookup)
        _, neighbors = index.search(queries, config.candidate_k)
        rows: list[tuple[str, str]] = []
        for user, candidate_rows in zip(batch_users, neighbors, strict=True):
            seen = set(histories.get(user, [])) if config.exclude_seen else set()
            recommended = [candidates.article_ids[row] for row in candidate_rows
                           if candidates.article_ids[row] not in seen][:config.top_k]
            if len(recommended) < config.top_k and not config.allow_short:
                raise ValueError(
                    f"User {user!r} has only {len(recommended)} eligible candidates; "
                    f"{config.top_k} required. Increase --candidate-k, reduce --top-k, "
                    "or explicitly use --allow-short."
                )
            rows.extend((user, article) for article in recommended)
        yield pd.DataFrame(rows, columns=["userID", "articleID"])


def recommend_users(
    history: pd.DataFrame, table: EmbeddingTable, config: SearchConfig,
    user_ids: Sequence[str] | None = None, candidate_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Materialize streamed recommendations for callers requiring one DataFrame."""
    return pd.concat(iter_recommend_users(history, table, config, user_ids, candidate_ids), ignore_index=True)


def recommend_similar(
    table: EmbeddingTable, article_id: str, top_k: int, metric: str,
    backend: str = "faiss", exclude_self: bool = False, candidate_block_size: int = 4096,
) -> pd.DataFrame:
    """Reproduce article neighbors; keep the query itself unless explicitly excluded."""
    article_id = normalize_ids([article_id], "query articleID")[0]
    top_k = positive_int(top_k, "top_k")
    if not isinstance(exclude_self, bool):
        raise ValueError("exclude_self must be a boolean.")
    lookup = {article: row for row, article in enumerate(table.article_ids)}
    if article_id not in lookup:
        raise ValueError(f"Unknown query article: {article_id}")
    index = ExactIndex(table.vectors, metric, backend, candidate_block_size)
    scores, rows = index.search(table.vectors[[lookup[article_id]]], top_k + int(exclude_self))
    selected = [(article_id, table.article_ids[row], float(score))
                for row, score in zip(rows[0], scores[0], strict=True)
                if not exclude_self or table.article_ids[row] != article_id][:top_k]
    score_name = "squared_l2_distance" if metric == "l2" else "cosine_similarity"
    return pd.DataFrame(selected, columns=["query_articleID", "articleID", score_name])
