"""PyG GraphSAGE from ``GraphSAGE_pyg.ipynb`` with explicit data repairs.

This optional backend retains the original legacy ``NeighborSampler`` and
``torch_cluster.random_walk`` implementation. It requires compatible PyTorch,
PyG, torch-sparse and torch-cluster installations. Other recommendation backends
do not import this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from numbers import Real
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch_cluster import random_walk
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

try:
    from torch_geometric.loader import NeighborSampler as RawNeighborSampler
except ImportError:  # Compatibility with the source notebook's older PyG.
    from torch_geometric.data import NeighborSampler as RawNeighborSampler

from .artifacts import EmbeddingTable
from .pyg_data import build_graph_arrays
from .sampling import validate_neighborhoods
from .utils import atomic_path, positive_int, resolve_device, seed_everything, validate_seed

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PyGConfig:
    """Actual executed notebook parameters, rather than its unused Config.

    The notebook's training cells use 50 epochs, learning rate 0.01, batches
    of 256 and neighborhood sizes [10, 10]. Its earlier Config values differ.
    ``undirected`` is an explicit optional modeling change, disabled by default.
    """

    hidden_dim: int = 64
    num_layers: int = 2
    neighborhood_nums: tuple[int, ...] = (10, 10)
    learning_rate: float = 0.01
    epochs: int = 50
    batch_size: int = 256
    num_workers: int = 0
    seed: int = 22
    device: str = "auto"
    undirected: bool = False
    deterministic: bool = False

    def __post_init__(self) -> None:
        """Reject invalid dimensions and inconsistent layer/sampler counts."""
        for name in ("hidden_dim", "num_layers", "epochs", "batch_size"):
            object.__setattr__(self, name, positive_int(getattr(self, name), name))
        object.__setattr__(self, "num_workers", positive_int(self.num_workers, "num_workers", allow_zero=True))
        object.__setattr__(self, "neighborhood_nums", validate_neighborhoods(self.neighborhood_nums))
        object.__setattr__(self, "seed", validate_seed(self.seed))
        if len(self.neighborhood_nums) != self.num_layers:
            raise ValueError("PyG needs one neighborhood size per graph layer.")
        if isinstance(self.learning_rate, bool) or not isinstance(self.learning_rate, Real) or not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("PyG learning_rate must be finite and positive.")
        object.__setattr__(self, "learning_rate", float(self.learning_rate))
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a nonempty device string.")
        if not isinstance(self.undirected, bool) or not isinstance(self.deterministic, bool):
            raise ValueError("undirected and deterministic must be bools.")


class TripletNeighborSampler(RawNeighborSampler):
    """Use the source's one-step walk positive and random negative sampling.

    RawNeighborSampler stores the transposed adjacency. All graph nodes are
    anchors, including nodes with zero incoming degree in the directed graph.
    Zero-degree behavior is left to the installed random-walk implementation;
    returned self-repeats are retained. Invalid negative node IDs raise an
    explicit error instead of silently selecting the final feature row.
    """

    def sample(self, batch: Sequence[int] | torch.Tensor) -> Any:
        """Return sampled neighborhoods for anchors, positives and negatives."""
        batch = torch.as_tensor(batch)
        if batch.ndim != 1 or not batch.numel() or batch.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError("PyG anchor batches must be nonempty one-dimensional integer IDs.")
        batch = batch.to(dtype=torch.long)
        if bool((batch < 0).any()) or bool((batch >= self.adj_t.size(1)).any()):
            raise ValueError("PyG anchor ID is outside the graph.")
        row, col, _ = self.adj_t.coo()
        pos_batch = random_walk(
            row, col, batch, walk_length=1, coalesced=False
        )[:, 1]
        if bool((pos_batch < 0).any()) or bool((pos_batch >= self.adj_t.size(1)).any()):
            raise ValueError(
                "The installed random_walk implementation returned an invalid "
                "node ID for a one-step positive. Inspect its zero-degree "
                "behavior and graph data. --undirected is available only as "
                "an intentional change to graph topology; no seeds or "
                "positive examples were automatically replaced."
            )
        neg_batch = torch.randint(
            0, self.adj_t.size(1), (batch.numel(),), dtype=torch.long
        )
        # As in the source, negatives may include a positive or the anchor.
        triplets = torch.cat([batch, pos_batch, neg_batch], dim=0)
        return super().sample(triplets)


class SAGE(nn.Module):
    """Mean SAGEConv layers with the source's hidden activation and dropout."""

    def __init__(self, in_channels: int, hidden_channels: int, num_layers: int) -> None:
        """Build graph layers with ReLU/dropout between consecutive layers."""
        super().__init__()
        positive_int(in_channels, "in_channels")
        positive_int(hidden_channels, "hidden_channels")
        positive_int(num_layers, "num_layers")
        self.num_layers = num_layers
        self.convs = nn.ModuleList(
            SAGEConv(in_channels if index == 0 else hidden_channels, hidden_channels)
            for index in range(num_layers)
        )

    def forward(self, x: torch.Tensor, adjs: Sequence[Any]) -> torch.Tensor:
        """Encode a sampled computation graph; target nodes come first."""
        if len(adjs) != self.num_layers:
            raise ValueError("Sampled adjacency count must match SAGE layer count.")
        for index, (edge_index, _, size) in enumerate(adjs):
            x_target = x[: size[1]]
            x = self.convs[index]((x, x_target), edge_index)
            if index != self.num_layers - 1:
                x = x.relu()
                x = F.dropout(x, p=0.5, training=self.training)
        return x

    def full_forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Encode all nodes using the source's full-graph inference path."""
        for index, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if index != self.num_layers - 1:
                x = x.relu()
                x = F.dropout(x, p=0.5, training=self.training)
        return x


def train_epoch(
    model: SAGE,
    loader: TripletNeighborSampler,
    x: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train with the source's positive/negative log-sigmoid objective.

    The reporting denominator remains the full graph's node count, matching
    the notebook, and all graph nodes remain training anchors.
    """
    model.train()
    total_loss = 0.0
    batch_count = 0
    for _, node_ids, adjs in loader:
        if model.num_layers == 1:
            adjs = [adjs]
        adjs = [adj.to(device) for adj in adjs]
        optimizer.zero_grad()
        out = model(x[node_ids.to(device)], adjs)
        if out.shape[0] == 0 or out.shape[0] % 3:
            raise RuntimeError("PyG triplet output must contain three equal-sized blocks.")
        anchors, positives, negatives = out.split(out.size(0) // 3, dim=0)
        positive_loss = F.logsigmoid((anchors * positives).sum(-1)).mean()
        negative_loss = F.logsigmoid(-(anchors * negatives).sum(-1)).mean()
        loss = -positive_loss - negative_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("PyG training produced a non-finite loss.")
        loss.backward()
        if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
               for parameter in model.parameters()):
            raise FloatingPointError("PyG gradient is nonfinite; optimizer step aborted.")
        optimizer.step()
        total_loss += float(loss.detach().cpu()) * anchors.size(0)
        batch_count += 1
    if batch_count == 0:
        raise ValueError("PyG training produced no batches.")
    return total_loss / x.size(0)


def _seed_worker(worker_id: int) -> None:
    """Make subprocess RNG streams explicit for a fixed worker count."""
    del worker_id
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def fit_graphsage_pyg(
    history: pd.DataFrame,
    features: EmbeddingTable,
    model_dir: Path,
    config: PyGConfig,
) -> EmbeddingTable:
    """Train PyG GraphSAGE and export article embeddings in stable ID order.

    Args:
        history: Interaction rows with user IDs, article IDs, regions/countries.
        features: Article text embeddings; graph features are aligned by ID.
        model_dir: Directory receiving the final ``graphsage_pyg.pt`` weights.
        config: Model, sampling and execution settings.

    Returns:
        Final-epoch article vectors, with configuration and repair metadata.

    Notes:
        The original PyG code keeps the last epoch, unlike the custom
        GraphSAGE notebook's best-loss checkpoint. This distinction is retained.
        The notebook's unused classification ``test()`` accesses nonexistent
        labels/masks and is intentionally not presented as an evaluation.
    """
    seed_everything(config.seed, use_torch=True, deterministic=config.deterministic)
    graph = build_graph_arrays(history, features, undirected=config.undirected)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(resolve_device(config.device))
    data = Data(
        x=torch.from_numpy(graph.x),
        edge_index=torch.from_numpy(graph.edge_index),
    )
    if not config.undirected:
        LOGGER.info(
            "Preserving directed user-to-article edges and all %d anchors "
            "(%d nodes have zero incoming degree).",
            len(graph.anchor_nodes), graph.metadata["zero_in_degree_count"],
        )
    loader = TripletNeighborSampler(
        data.edge_index,
        node_idx=torch.from_numpy(graph.anchor_nodes),
        sizes=list(config.neighborhood_nums),
        batch_size=config.batch_size,
        shuffle=True,
        num_nodes=data.num_nodes,
        num_workers=config.num_workers,
        generator=torch.Generator().manual_seed(config.seed),
        worker_init_fn=_seed_worker,
    )
    model = SAGE(data.num_node_features, config.hidden_dim, config.num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    losses: list[float] = []
    for epoch in range(1, config.epochs + 1):
        loss = train_epoch(model, loader, x, optimizer, device)
        losses.append(loss)
        LOGGER.info("PyG epoch %d/%d: loss=%.6f", epoch, config.epochs, loss)

    model.eval()
    with torch.no_grad():
        all_embeddings = model.full_forward(x, edge_index)
        offset = len(graph.user_ids)
        vectors = all_embeddings[offset : offset + len(graph.article_ids)].cpu().numpy()
    if not np.isfinite(vectors).all():
        raise FloatingPointError("PyG exported non-finite article embeddings.")
    with atomic_path(model_dir / "graphsage_pyg.pt", overwrite=True) as temporary:
        torch.save(model.state_dict(), temporary)
    metadata = {
        "config": asdict(config),
        "graph": graph.metadata,
        "user_ids": graph.user_ids,
        "checkpoint_policy": "last_epoch",
        "training_losses": losses,
        "default_metric": "l2",
        "source_notebook": "GraphSAGE_pyg.ipynb",
        "reproducibility": "fixed seed and fixed worker count; GPU/backend limitations apply",
    }
    return EmbeddingTable(
        article_ids=graph.article_ids,
        vectors=np.ascontiguousarray(vectors, dtype=np.float32),
        method="graphsage-pyg",
        metadata=metadata,
    )
