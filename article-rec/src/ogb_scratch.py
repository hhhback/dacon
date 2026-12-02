"""Optional dataset/loader setup from ``GraphSAGE_ogb_scratch.ipynb``.

The supplied notebook ends after dataset and neighbor-loader construction.
It contains no model, training loop, article recommendation or evaluation
result. This helper preserves that limited scope without inventing a trainer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .utils import positive_int, seed_everything, validate_seed


@dataclass
class OGBProductsSetup:
    """The source notebook's dataset, data, split, evaluator and loader."""

    dataset: Any
    data: Any
    split_idx: dict[str, Any]
    evaluator: Any
    train_loader: Any


def _seed_worker(worker_id: int) -> None:
    """Seed worker-local Python and NumPy streams from the loader generator."""
    del worker_id
    import random
    import numpy as np
    import torch
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def load_ogb_products(
    root: Path,
    *,
    batch_size: int = 1024,
    num_workers: int = 0,
    seed: int = 22,
) -> OGBProductsSetup:
    """Load ogbn-products and prepare the source's [15, 10, 5] sampler.

    Args:
        root: Explicit dataset directory; OGB may download data when absent.
        batch_size: Number of training seed nodes per sampled batch.
        num_workers: Number of DataLoader subprocesses.
        seed: Explicit loader seed; results can differ across worker counts.

    Returns:
        Components needed to continue the original unfinished experiment.

    Raises:
        ImportError: The optional OGB/PyG sampling dependencies are missing.
        ValueError: Invalid execution settings.
    """
    batch_size = positive_int(batch_size, "batch_size")
    num_workers = positive_int(num_workers, "num_workers", allow_zero=True)
    seed = validate_seed(seed)
    if not isinstance(root, (str, Path)) or (isinstance(root, str) and not root.strip()):
        raise ValueError("OGB root must be an explicit nonempty directory path.")
    root = Path(root).expanduser()
    if root.exists() and not root.is_dir():
        raise ValueError("OGB root must be a directory, not a file.")
    import torch
    from ogb.nodeproppred import Evaluator, PygNodePropPredDataset
    try:
        from torch_geometric.loader import NeighborSampler
    except ImportError:
        from torch_geometric.data import NeighborSampler

    seed_everything(seed, use_torch=True)
    dataset = PygNodePropPredDataset("ogbn-products", root=str(root))
    split_idx = dataset.get_idx_split()
    evaluator = Evaluator(name="ogbn-products")
    data = dataset[0]
    train_loader = NeighborSampler(
        data.edge_index,
        node_idx=split_idx["train"],
        sizes=[15, 10, 5],
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
        worker_init_fn=_seed_worker,
    )
    return OGBProductsSetup(dataset, data, split_idx, evaluator, train_loader)
