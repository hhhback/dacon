"""Original article-user walks and CBOW training with bounded corpus memory."""

from __future__ import annotations

import logging
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

from .artifacts import EmbeddingTable
from .utils import atomic_path, normalize_ids, positive_int, seed_everything, validate_seed

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeepWalkConfig:
    """Original CBOW defaults; workers=1 reduces, but does not guarantee, drift."""

    num_walks: int = 64
    walk_length: int = 50
    embedding_size: int = 128
    epochs: int = 300
    workers: int = 3
    seed: int = 22
    pretrained_model: Path | None = None

    def __post_init__(self) -> None:
        for name in ("num_walks", "walk_length", "embedding_size", "epochs", "workers"):
            object.__setattr__(self, name, positive_int(getattr(self, name), name))
        object.__setattr__(self, "seed", validate_seed(self.seed))


def grouped_adjacency(frame: pd.DataFrame, source: str, target: str) -> dict[str, list[str]]:
    """Keep sorted group keys, event order and repeated-edge sampling weights."""
    if not frame.columns.is_unique:
        raise ValueError("Interaction column names must be unique.")
    missing = {source, target}.difference(frame.columns)
    if missing:
        raise ValueError(f"Interaction table is missing columns: {sorted(missing)}")
    normalized = pd.DataFrame({
        source: normalize_ids(frame[source], name=source),
        target: normalize_ids(frame[target], name=target),
    })
    return {
        key: group[target].tolist()
        for key, group in normalized.groupby(source, sort=True)
    }


def _iter_walks(
    num_walks: int, walk_length: int, node_list: Sequence[str],
    node_to_edge: Mapping[str, Sequence[str]],
    edge_to_node: Mapping[str, Sequence[str]], rng: Any,
) -> Iterator[list[str]]:
    for initial_node in node_list:
        for _ in range(num_walks):
            walk = [initial_node]
            while len(walk) < walk_length:
                users = node_to_edge.get(walk[-1], ())
                if not users:
                    raise ValueError(f"Article has no user edges: {walk[-1]!r}")
                user = rng.choice(users)
                articles = edge_to_node.get(user, ())
                if not articles:
                    raise ValueError(f"User has no article edges: {user!r}")
                walk.append(rng.choice(articles))
            yield walk


def random_walk(
    num_walks: int, walk_length: int, node_list: Sequence[str],
    node_to_edge: Mapping[str, Sequence[str]],
    edge_to_node: Mapping[str, Sequence[str]],
) -> list[list[str]]:
    """Compatibility helper using the original global Python RNG and list output."""
    positive_int(num_walks, "num_walks")
    positive_int(walk_length, "walk_length")
    return list(_iter_walks(num_walks, walk_length, node_list, node_to_edge, edge_to_node, random))


class WalkCorpus:
    """Recreate the same ordered walks on every Gensim pass using a local RNG.

    Memory is O(graph edges + one walk), instead of O(nodes * walks * length).
    Repeated edges and self returns are preserved. Input adjacency lists are
    snapshotted, so later caller mutations cannot change subsequent epochs.
    """

    def __init__(
        self, num_walks: int, walk_length: int, node_list: Sequence[str],
        node_to_edge: Mapping[str, Sequence[str]],
        edge_to_node: Mapping[str, Sequence[str]], seed: int = 22,
    ) -> None:
        self.num_walks = positive_int(num_walks, "num_walks")
        self.walk_length = positive_int(walk_length, "walk_length")
        self.seed = validate_seed(seed)
        self.nodes = tuple(node_list)
        if not self.nodes:
            raise ValueError("A walk corpus needs at least one article.")
        self.node_to_edge = {key: tuple(values) for key, values in node_to_edge.items()}
        self.edge_to_node = {key: tuple(values) for key, values in edge_to_node.items()}

    def __len__(self) -> int:
        return len(self.nodes) * self.num_walks

    def __iter__(self) -> Iterator[list[str]]:
        return _iter_walks(
            self.num_walks, self.walk_length, self.nodes, self.node_to_edge,
            self.edge_to_node, random.Random(self.seed),
        )


class BestEpochCallback:
    """Atomically save the lowest epoch loss delta, matching the source criterion."""

    def __init__(self, checkpoint: Path) -> None:
        self.checkpoint = Path(checkpoint).expanduser()
        self.epoch = 1
        self.previous_cumulative_loss = 0.0
        self.best_loss = math.inf
        self.best_epoch: int | None = None
        self.epoch_losses: list[float] = []

    def on_train_begin(self, model: Any) -> None:
        """Gensim callback protocol."""

    def on_train_end(self, model: Any) -> None:
        """Gensim callback protocol."""

    def on_epoch_begin(self, model: Any) -> None:
        """Gensim callback protocol."""

    def on_epoch_end(self, model: Any) -> None:
        """Reject invalid loss and publish a checkpoint only after a successful save."""
        cumulative = float(model.get_latest_training_loss())
        loss = cumulative - self.previous_cumulative_loss
        if not math.isfinite(loss) or loss < 0:
            raise FloatingPointError("Word2Vec cumulative training loss is non-finite or decreased.")
        if loss < self.best_loss:
            detached = {
                name: getattr(model, name)
                for name in ("callbacks", "corpus_iterable") if hasattr(model, name)
            }
            try:
                for name in detached:
                    setattr(model, name, None)
                with atomic_path(self.checkpoint, overwrite=True) as temporary:
                    # A file handle disables special array/sidecar handling,
                    # including nested SaveLoad members such as model.wv.
                    with temporary.open("wb") as handle:
                        model.save(handle)
            finally:
                for name, value in detached.items():
                    setattr(model, name, value)
            self.best_loss, self.best_epoch = loss, self.epoch
            LOGGER.info("DeepWalk epoch %d: new lowest loss %.6f", self.epoch, loss)
        self.previous_cumulative_loss = cumulative
        self.epoch_losses.append(loss)
        self.epoch += 1


def fit_deepwalk(history: pd.DataFrame, model_dir: Path, config: DeepWalkConfig) -> EmbeddingTable:
    """Train original sg=0 CBOW or load an existing trusted Gensim checkpoint.

    Args:
        history: userID/articleID events, retaining repeat views.
        model_dir: Destination for deepwalk.model and common artifacts.
        config: Notebook defaults or an existing pretrained_model path.

    Returns:
        ID-aligned vectors reloaded from the best training-loss checkpoint.
    """
    if history.empty:
        raise ValueError("DeepWalk requires at least one interaction.")
    article_to_user = grouped_adjacency(history, "articleID", "userID")
    user_to_article = grouped_adjacency(history, "userID", "articleID")
    article_ids = list(article_to_user)
    source_model = None if config.pretrained_model is None else Path(config.pretrained_model).expanduser().resolve()
    if source_model is not None and not source_model.is_file():
        raise FileNotFoundError(f"DeepWalk model does not exist: {source_model}")
    try:
        from gensim.models import Word2Vec
    except ImportError as exc:
        raise ImportError("Cannot import gensim or a required dependency; see README.") from exc

    output_dir = Path(model_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "deepwalk.model"
    if source_model is not None:
        model = Word2Vec.load(str(source_model))
        run_metadata = {"loaded_model": str(source_model), "trained_in_this_run": False}
    else:
        seed_everything(config.seed)
        corpus = WalkCorpus(
            config.num_walks, config.walk_length, article_ids,
            article_to_user, user_to_article, config.seed,
        )
        callback = BestEpochCallback(checkpoint)
        Word2Vec(
            sentences=corpus, seed=config.seed, epochs=config.epochs, min_count=1,
            vector_size=config.embedding_size, sg=0, window=config.walk_length,
            compute_loss=True, workers=config.workers, callbacks=[callback],
        )
        if callback.best_epoch is None:
            raise RuntimeError("Word2Vec completed without a best-epoch checkpoint.")
        model = Word2Vec.load(str(checkpoint))
        run_metadata = {
            "trained_in_this_run": True, "checkpoint": checkpoint.name,
            "best_epoch": callback.best_epoch, "best_training_loss": callback.best_loss,
            "epoch_training_losses": callback.epoch_losses,
            "walk_corpus": "reiterable; same local-RNG corpus each epoch",
            "checkpoint_format": "single Gensim file via file handle; no sidecars",
        }
    missing = [item for item in article_ids if item not in model.wv.key_to_index]
    if missing:
        raise ValueError(f"Word2Vec vocabulary is missing history article IDs: {missing[:5]}")
    vectors = np.stack([model.wv[item] for item in article_ids]).astype(np.float32, copy=False)
    settings = asdict(config)
    settings["pretrained_model"] = None if source_model is None else str(source_model)
    return EmbeddingTable(article_ids, vectors, "deepwalk", {
        "source_notebook": "DeepWalk.ipynb", "config": settings,
        "effective_model": {"sg": int(model.sg), "window": int(model.window),
                            "vector_size": int(model.vector_size), "min_count": int(model.min_count)},
        "retrieval_metric": "l2", "l2_normalized": False,
        "article_order": "sorted articleID group keys", **run_metadata,
    })
