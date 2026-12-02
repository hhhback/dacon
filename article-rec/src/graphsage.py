"""Custom GraphSAGE from ``GraphSAGE.ipynb``.

The final notebook definitions are retained: item-user-item neighborhood
sampling, mean pooling with Tanh, concatenation, unit normalization and the
positive/negative sigmoid objective.  The source's effective Adam learning
rate is 1e-5, despite the unused Config.lr value of 0.001.

Execution repairs are explicit: adjacency follows the actually sampled nodes;
padding has a mask; negative roots retain their global article ID; zero norms
do not produce NaNs.  Padding is excluded from the loss, but the root position
remains included, as in the notebook.  An empty required negative pool raises
an error rather than substituting an unrelated sampling policy.
"""

from __future__ import annotations

import logging
import random
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from .artifacts import EmbeddingTable
from .sampling import ArticleGraphSampler, validate_neighborhoods
from .utils import atomic_path, normalize_ids, positive_int, resolve_device, seed_everything, validate_seed

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class GraphSAGEConfig:
    """Training settings taken from the effective notebook execution.

    Attributes:
        hidden_dim: Projection and graph-layer width.
        neighborhood_nums: Item-user-item samples per depth; length is K.
        lr: Effective Adam learning rate from notebook Cell 14.
        epochs: Number of complete passes over target articles.
        batch_size: Target articles per minibatch.
        num_workers: DataLoader workers; use zero for interactive debugging.
        seed: Seed for Python, NumPy, PyTorch and loader workers.
        device: ``auto``, ``cpu`` or a PyTorch device such as ``cuda:0``.
        max_sampling_iterations: Maximum BFS node expansions per subgraph.
        deterministic: Opt into PyTorch's deterministic-algorithm checks.
    """

    hidden_dim: int = 128
    neighborhood_nums: tuple[int, ...] = (5, 5)
    lr: float = 1e-5
    epochs: int = 50
    batch_size: int = 128
    num_workers: int = 4
    seed: int = 22
    device: str = "auto"
    max_sampling_iterations: int = 1000
    deterministic: bool = False

    def __post_init__(self) -> None:
        """Reject settings that cannot produce a training run."""
        for name in ("hidden_dim", "epochs", "batch_size", "max_sampling_iterations"):
            object.__setattr__(self, name, positive_int(getattr(self, name), name))
        object.__setattr__(self, "num_workers", positive_int(self.num_workers, "num_workers", allow_zero=True))
        object.__setattr__(self, "neighborhood_nums", validate_neighborhoods(self.neighborhood_nums))
        object.__setattr__(self, "seed", validate_seed(self.seed))
        if isinstance(self.lr, bool) or not isinstance(self.lr, Real) or not np.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be a positive finite number.")
        object.__setattr__(self, "lr", float(self.lr))
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a nonempty device string.")
        if not isinstance(self.deterministic, bool):
            raise ValueError("deterministic must be a bool.")


class CustomDataset(Dataset):
    """Adapt the pure-Python ArticleGraphSampler to a PyTorch DataLoader."""

    def __init__(
        self, history: pd.DataFrame, total_items: list[int],
        neighborhood_nums: tuple[int, ...], train: bool = True,
        *, max_sampling_iterations: int = 1000,
    ) -> None:
        self.sampler = ArticleGraphSampler(
            history, total_items, neighborhood_nums, train,
            max_sampling_iterations=max_sampling_iterations,
        )
        self.target_nodes = self.sampler.target_nodes

    def __len__(self) -> int:
        return len(self.sampler)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.sampler[index]


def make_collate_fn(samples: list[dict[str, Any]]) -> dict[str, Tensor]:
    """Pad actual graph sizes and mark slots that must not enter the loss.

    Padding uses a safe index of zero plus an explicit validity mask.  It never
    evaluates ``feature[-1]``, which would select the final real article.
    """
    if not samples:
        raise ValueError("Cannot collate an empty GraphSAGE minibatch.")
    train = samples[0]["train"]
    if not isinstance(train, bool):
        raise ValueError("Graph sample train flags must be bools.")
    if any(sample["train"] != train for sample in samples):
        raise ValueError("Cannot mix training and prediction samples.")
    batch_size, max_len = len(samples), max(len(sample["nodes"]) for sample in samples)
    nodes = np.zeros((batch_size, max_len), dtype=np.int64)
    negatives = np.zeros_like(nodes)
    adjacency = np.zeros((batch_size, max_len, max_len), dtype=np.float32)
    valid = np.zeros((batch_size, max_len), dtype=bool)
    for row, sample in enumerate(samples):
        size = len(sample["nodes"])
        if not size or np.asarray(sample["adj"]).shape != (size, size):
            raise ValueError("Each graph needs nodes and a matching square adjacency.")
        positive_int(sample["target_node"], "target_node", allow_zero=True)
        if sample["target_node"] >= size:
            raise ValueError("Graph target_node is outside its local node array.")
        for node in sample["nodes"]:
            positive_int(node, "node index", allow_zero=True)
        if not np.isfinite(sample["adj"]).all() or (np.asarray(sample["adj"]) < 0).any():
            raise ValueError("Graph adjacency must contain finite nonnegative weights.")
        nodes[row, :size] = sample["nodes"]
        adjacency[row, :size, :size] = sample["adj"]
        valid[row, :size] = True
        if train:
            if len(sample["neg_nodes"]) != size:
                raise ValueError("Positive and negative graphs must have the same node count.")
            for node in sample["neg_nodes"]:
                positive_int(node, "negative node index", allow_zero=True)
            negatives[row, :size] = sample["neg_nodes"]
    batch = {
        "adj": torch.from_numpy(adjacency),
        "valid_mask": torch.from_numpy(valid),
        "target_nodes": torch.tensor([sample["target_node"] for sample in samples]),
    }
    if train:
        batch.update(pos_nodes=torch.from_numpy(nodes), neg_nodes=torch.from_numpy(negatives))
    else:
        batch["nodes"] = torch.from_numpy(nodes)
    return batch


class MeanPoolingAggregator(nn.Module):
    """Average adjacent features, then apply a linear map and Tanh."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.W = nn.Linear(input_dim, output_dim)
        self.activation = nn.Tanh()

    def forward(self, adj: Tensor, x: Tensor) -> Tensor:
        """Use the final notebook's denominator epsilon of 1e-9."""
        pooled = torch.bmm(adj, x) / (adj.sum(dim=2, keepdim=True) + 1e-9)
        return self.activation(self.W(pooled))


class GraphSAGELayer(nn.Module):
    """Concatenate root and pooled features, transform and L2-normalize."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.Aggregator = MeanPoolingAggregator(input_dim, hidden_dim)
        self.W = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.activation = nn.Tanh()

    def forward(self, adj: Tensor, x: Tensor) -> Tensor:
        """Preserve nonzero norms exactly and leave zero vectors as zero."""
        output = self.activation(self.W(torch.cat([x, self.Aggregator(adj, x)], dim=-1)))
        norm = torch.linalg.norm(output, dim=2, keepdim=True)
        # Only the undefined zero-norm case differs from the original division.
        return output / torch.where(norm > 0, norm, torch.ones_like(norm))


class GraphSAGE(nn.Module):
    """Apply the notebook's K mean-pooling layers on one sampled graph."""

    def __init__(self, input_dim: int, hidden_dim: int, K: int) -> None:
        super().__init__()
        positive_int(input_dim, "input_dim")
        positive_int(hidden_dim, "hidden_dim")
        positive_int(K, "K")
        self.layers = nn.ModuleList([
            GraphSAGELayer(input_dim if depth == 0 else hidden_dim, hidden_dim)
            for depth in range(K)
        ])

    def forward(self, nodes: Tensor, adj: Tensor, feature: Tensor, valid_mask: Tensor) -> Tensor:
        """Prevent padding features and layer biases from entering the graph."""
        mask = valid_mask.unsqueeze(-1)
        output = feature[nodes] * mask
        for layer in self.layers:
            output = layer(adj, output) * mask
        return output


class MyModel(nn.Module):
    """Text projection and the final notebook's unsupervised graph objective.

    No dropout or max-margin loss is introduced.  Both positive and negative
    graph positions include the root, matching the original objective.
    """

    def __init__(self, input_dim: int, hidden_dim: int, K: int) -> None:
        super().__init__()
        positive_int(input_dim, "input_dim")
        positive_int(hidden_dim, "hidden_dim")
        positive_int(K, "K")
        self.W = nn.Linear(input_dim, hidden_dim, bias=False)
        self.graph_sage = GraphSAGE(hidden_dim, hidden_dim, K)
        self.activation = nn.Sigmoid()

    def _project_nodes(self, feature: Tensor, *node_batches: Tensor) -> tuple[Tensor, list[Tensor]]:
        """Project each used article once instead of projecting the full catalog.

        Index remapping keeps the same Linear layer and autograd accumulation.
        Floating-point summation order may differ; state_dict keys are unchanged.
        """
        if feature.ndim != 2 or feature.shape[1] != self.W.in_features:
            raise ValueError("feature must be a matrix matching the projection input width.")
        if any(nodes.ndim != 2 or nodes.dtype != torch.long or nodes.numel() == 0 for nodes in node_batches):
            raise ValueError("Node batches must be nonempty two-dimensional int64 tensors.")
        unique, inverse = torch.unique(torch.cat([nodes.reshape(-1) for nodes in node_batches]), return_inverse=True)
        if bool(unique[0] < 0) or bool(unique[-1] >= len(feature)):
            raise ValueError("A graph node index is outside the feature matrix.")
        projected = self.W(feature[unique])
        chunks = inverse.split([nodes.numel() for nodes in node_batches])
        return projected, [chunk.reshape_as(nodes) for chunk, nodes in zip(chunks, node_batches)]

    def forward(
        self, pos_nodes: Tensor, neg_nodes: Tensor, target_nodes: Tensor,
        adj: Tensor, feature: Tensor, valid_mask: Tensor,
    ) -> Tensor:
        """Average original log-sigmoid terms over real, unpadded positions."""
        projected, (positive_ids, negative_ids) = self._project_nodes(feature, pos_nodes, neg_nodes)
        positive = self.graph_sage(positive_ids, adj, projected, valid_mask)
        negative = self.graph_sage(negative_ids, adj, projected, valid_mask)
        rows = torch.arange(positive.size(0), device=positive.device)
        root = positive[rows, target_nodes, :].unsqueeze(1)
        pos_log = torch.log(self.activation(torch.sum(root * positive, dim=2)) + 1e-9)
        neg_log = torch.log(self.activation(torch.sum(-root * negative, dim=2)) + 1e-9)
        return (-pos_log - neg_log).masked_select(valid_mask).mean()

    def predict(
        self, nodes: Tensor, target_nodes: Tensor, adj: Tensor,
        feature: Tensor, valid_mask: Tensor,
    ) -> Tensor:
        """Return one final-layer embedding for each target article."""
        projected, (local_nodes,) = self._project_nodes(feature, nodes)
        output = self.graph_sage(local_nodes, adj, projected, valid_mask)
        rows = torch.arange(output.size(0), device=output.device)
        return output[rows, target_nodes, :]


def _seed_worker(worker_id: int) -> None:
    """Seed Python/NumPy sampling in each spawned DataLoader worker."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _init_weights(module: nn.Module) -> None:
    """Initialize only Linear weights with the notebook's Xavier rule."""
    if type(module) is nn.Linear:
        nn.init.xavier_uniform_(module.weight)


def train_epoch(
    model: MyModel, optimizer: torch.optim.Optimizer, loader: DataLoader,
    feature: Tensor, device: str,
) -> float:
    """Train once and average minibatch losses, as in the notebook."""
    model.train()
    if len(loader) == 0:
        raise ValueError("GraphSAGE training loader has no batches.")
    total_loss = 0.0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad()
        loss = model(feature=feature, **batch)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite custom GraphSAGE loss; no checkpoint was written for this step.")
        loss.backward()
        if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
               for parameter in model.parameters()):
            raise FloatingPointError("Nonfinite custom GraphSAGE gradient; optimizer step aborted.")
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def generate_embedding(model: MyModel, loader: DataLoader, feature: Tensor, device: str) -> np.ndarray:
    """Extract target embeddings with a fresh sampled neighborhood per item."""
    model.eval()
    batches = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        batches.append(model.predict(feature=feature, **batch).cpu().numpy())
    if not batches:
        raise ValueError("GraphSAGE embedding loader has no batches.")
    result = np.concatenate(batches, axis=0)
    if not np.isfinite(result).all():
        raise FloatingPointError("Custom GraphSAGE produced nonfinite embeddings.")
    return result


def fit_graphsage(
    history: pd.DataFrame, features: EmbeddingTable,
    model_dir: Path, config: GraphSAGEConfig,
) -> EmbeddingTable:
    """Fit custom GraphSAGE and return best-checkpoint article embeddings.

    Args:
        history: Event rows containing ``userID`` and ``articleID``.
        features: Article text embeddings with explicit row-to-ID mapping.
        model_dir: Output directory for ``graphsage.pt``.
        config: Architecture, sampling, optimization and device settings.

    Returns:
        Embeddings ordered by article first occurrence in the history.

    Raises:
        ValueError: Input IDs/features are missing, or no valid negatives exist.
        FloatingPointError: Loss, gradients or exported embeddings are nonfinite.
    """
    if not isinstance(history, pd.DataFrame) or history.empty or not {"userID", "articleID"}.issubset(history.columns):
        raise ValueError("GraphSAGE needs nonempty history with userID and articleID.")
    if not history.columns.is_unique:
        raise ValueError("GraphSAGE history column names must be unique.")
    history = history.copy()
    history["articleID"] = normalize_ids(history["articleID"].tolist(), "articleID")
    history["userID"] = normalize_ids(history["userID"].tolist(), "userID")
    article_ids = history["articleID"].unique().tolist()
    user_ids = history["userID"].unique().tolist()
    feature_lookup = {str(article): index for index, article in enumerate(features.article_ids)}
    missing = [article for article in article_ids if article not in feature_lookup]
    if missing:
        raise ValueError(f"Missing text embeddings for {len(missing)} interacted articles: {missing[:5]}")
    feature_values = np.ascontiguousarray(
        features.vectors[[feature_lookup[article] for article in article_ids]], dtype=np.float32,
    )
    if feature_values.ndim != 2 or not np.isfinite(feature_values).all():
        raise ValueError("GraphSAGE requires a finite two-dimensional feature matrix.")
    article_lookup = {article: index for index, article in enumerate(article_ids)}
    user_lookup = {user: index for index, user in enumerate(user_ids)}
    history["pre_articleID"] = history["articleID"].map(article_lookup)
    history["pre_userID"] = history["userID"].map(user_lookup)

    seed_everything(config.seed, use_torch=True, deterministic=config.deterministic)
    device = resolve_device(config.device)
    feature = torch.from_numpy(feature_values).to(device)
    total_items = list(range(len(article_ids)))
    train_dataset = CustomDataset(history, total_items, config.neighborhood_nums, train=True,
                                  max_sampling_iterations=config.max_sampling_iterations)
    valid_dataset = CustomDataset(history, total_items, config.neighborhood_nums, train=False,
                                  max_sampling_iterations=config.max_sampling_iterations)
    loader_kwargs = {
        "batch_size": config.batch_size, "drop_last": False,
        "num_workers": config.num_workers, "collate_fn": make_collate_fn,
        "worker_init_fn": _seed_worker,
    }
    # Separate generators avoid coupling shuffle/worker seeds to model init RNG.
    # Repeatability holds for fixed worker counts, not across worker-count changes.
    train_loader = DataLoader(train_dataset, shuffle=True,
                             generator=torch.Generator().manual_seed(config.seed), **loader_kwargs)
    valid_loader = DataLoader(valid_dataset, shuffle=False,
                             generator=torch.Generator().manual_seed(config.seed), **loader_kwargs)
    model = MyModel(feature.shape[1], config.hidden_dim, len(config.neighborhood_nums)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    model.apply(_init_weights)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / "graphsage.pt"
    best_loss, best_epoch = float("inf"), 0
    losses: list[float] = []
    for epoch in range(1, config.epochs + 1):
        loss = train_epoch(model, optimizer, train_loader, feature, device)
        losses.append(loss)
        LOGGER.info("GraphSAGE epoch %d/%d train_loss=%.6f", epoch, config.epochs, loss)
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            with atomic_path(checkpoint_path, overwrite=True) as temporary:
                torch.save({
                    "state_dict": model.state_dict(), "config": asdict(config),
                    "input_dim": int(feature.shape[1]), "article_ids": article_ids,
                    "best_epoch": best_epoch, "best_loss": best_loss,
                }, temporary)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    embeddings = generate_embedding(model, valid_loader, feature, device)
    return EmbeddingTable(
        article_ids=article_ids, vectors=embeddings, method="graphsage",
        metadata={
            "config": asdict(config), "best_epoch": best_epoch,
            "best_train_loss": best_loss, "train_losses": losses,
            "source": "GraphSAGE.ipynb", "default_metric": "cosine",
            "checkpoint": checkpoint_path.name,
            "projection_scope": "unique nodes in each batch",
            "reproducibility": "fixed seed and fixed worker count; GPU/backend limitations apply",
            "repairs": [
                "actual-size adjacency and negative samples",
                "masked batch padding, including loss masking",
                "global article ID at negative root",
                "zero-norm normalization guard",
                "explicit empty-negative-pool error",
            ],
        },
    )
