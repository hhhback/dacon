"""Validated item-user-item graph sampling without a PyTorch dependency.

Repeated events keep their sampling weight. Negative candidates are the
catalog minus articles seen by sampled users, in stable catalog order.
"""

from __future__ import annotations

import logging
import random
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from .utils import positive_int

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SampledSubgraph:
    """Actual-size graph with global article IDs and a local root position."""

    nodes: list[int]
    target_node: int
    adjacency: np.ndarray
    users: list[int]


def validate_neighborhoods(values: Sequence[int]) -> tuple[int, ...]:
    """Normalize nonempty positive integer neighbor counts without truncation."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        raise ValueError("neighborhood_nums must be a nonempty sequence of positive integers.")
    return tuple(positive_int(value, "neighborhood_nums") for value in values)


def _indices(values: Sequence[int], name: str) -> list[int]:
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be a sequence of nonnegative integer indices.")
    try:
        return [positive_int(value, name, allow_zero=True) for value in values]
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence of nonnegative integer indices.") from exc


def group_edges(frame: pd.DataFrame, source: str, target: str) -> dict[int, list[int]]:
    """Group validated nonnegative integer IDs while retaining duplicate events."""
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("Indexed history must be a DataFrame with unique column names.")
    if source not in frame or target not in frame:
        raise ValueError(f"Indexed history needs columns {source!r} and {target!r}.")
    selected = frame[[source, target]].copy()
    selected[source] = _indices(selected[source].tolist(), source)
    selected[target] = _indices(selected[target].tolist(), target)
    return {int(key): rows[target].tolist() for key, rows in selected.groupby(source)}


def _validate_mappings(
    node_to_edge: Mapping[int, Sequence[int]], edge_to_node: Mapping[int, Sequence[int]],
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Reject dangling or inconsistent graph references before any RNG draw."""
    if not isinstance(node_to_edge, Mapping) or not isinstance(edge_to_node, Mapping):
        raise ValueError("Graph adjacency inputs must be mappings.")
    nodes = {positive_int(key, "article index", allow_zero=True): _indices(value, "user index")
             for key, value in node_to_edge.items()}
    users = {positive_int(key, "user index", allow_zero=True): _indices(value, "article index")
             for key, value in edge_to_node.items()}
    user_sets = {user: set(items) for user, items in users.items()}
    node_sets = {node: set(edges) for node, edges in nodes.items()}
    for node, edges in node_sets.items():
        if any(edge not in user_sets or node not in user_sets[edge] for edge in edges):
            raise ValueError(f"Article {node} references a missing or nonreciprocal user edge.")
    for user, items in user_sets.items():
        if any(item not in node_sets or user not in node_sets[item] for item in items):
            raise ValueError(f"User {user} references an out-of-range or nonreciprocal article.")
    return nodes, users


def _sample_subgraph(
    target_node: int, neighborhood_nums: tuple[int, ...],
    node_to_edge: dict[int, list[int]], edge_to_node: dict[int, list[int]],
    max_sampling_iterations: int,
) -> SampledSubgraph:
    """Sample already validated graph mappings; avoid a catalog scan per item."""
    nodes, users, pairs = [target_node], [], []
    visited = {target_node}
    queue = deque([(target_node, 1)])
    iterations = 0
    while queue:
        current, depth = queue.popleft()
        if depth > len(neighborhood_nums):
            continue
        if iterations >= max_sampling_iterations:
            LOGGER.warning("Subgraph expansion reached its limit of %d at article %s",
                           max_sampling_iterations, target_node)
            break
        for _ in range(neighborhood_nums[depth - 1]):
            if not node_to_edge[current]:
                continue
            user = random.choice(node_to_edge[current])
            candidates = [node for node in edge_to_node[user] if node not in visited]
            if not candidates:
                continue
            neighbor = random.choice(candidates)
            users.append(user)
            nodes.append(neighbor)
            visited.add(neighbor)
            pairs.append((current, neighbor))
            queue.append((neighbor, depth + 1))
        iterations += 1
    local_index = {node: index for index, node in enumerate(nodes)}
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=np.float32)
    for left, right in pairs:
        adjacency[local_index[left], local_index[right]] = 1.0
        adjacency[local_index[right], local_index[left]] = 1.0
    return SampledSubgraph(nodes, local_index[target_node], adjacency, users)


def sample_subgraph(
    target_node: int, neighborhood_nums: tuple[int, ...],
    node_to_edge: dict[int, list[int]], edge_to_node: dict[int, list[int]],
    *, max_sampling_iterations: int = 1000,
) -> SampledSubgraph:
    """Sample validated article -> user -> article paths breadth-first.

    Attempts through an exhausted user are skipped, preserving the notebook's
    sampling rule. Explicitly listed isolated articles yield one-node graphs.
    The expansion limit defaults to 1000, and now stops at that exact count.
    It does not affect the default two-layer, [5, 5] neighborhood.
    """
    target = positive_int(target_node, "target_node", allow_zero=True)
    counts = validate_neighborhoods(neighborhood_nums)
    limit = positive_int(max_sampling_iterations, "max_sampling_iterations")
    nodes, users = _validate_mappings(node_to_edge, edge_to_node)
    if target not in nodes:
        raise ValueError(f"Target article index {target} is not in the graph.")
    return _sample_subgraph(target, counts, nodes, users, limit)


class ArticleGraphSampler:
    """Construct original positive/negative graphs from validated indexed logs."""

    def __init__(
        self, history: pd.DataFrame, total_items: list[int],
        neighborhood_nums: tuple[int, ...] = (5, 5), train: bool = True,
        *, max_sampling_iterations: int = 1000,
    ) -> None:
        self.neighborhood_nums = validate_neighborhoods(neighborhood_nums)
        self.max_sampling_iterations = positive_int(max_sampling_iterations, "max_sampling_iterations")
        if not isinstance(train, bool):
            raise ValueError("train must be a bool.")
        if not isinstance(history, pd.DataFrame) or history.empty:
            raise ValueError("Graph sampling needs nonempty indexed interaction history.")
        self.total_items = _indices(total_items, "total_items")
        if not self.total_items or len(set(self.total_items)) != len(self.total_items):
            raise ValueError("total_items must be nonempty and contain unique article indices.")
        self.article_to_user = group_edges(history, "pre_articleID", "pre_userID")
        self.user_to_article = group_edges(history, "pre_userID", "pre_articleID")
        self.target_nodes = sorted(self.article_to_user)
        if not set(self.target_nodes).issubset(self.total_items):
            raise ValueError("History contains article indices outside total_items.")
        self.train = train

    def __len__(self) -> int:
        return len(self.target_nodes)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Sample one graph; never substitute a different negative-pool rule."""
        if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(self):
            raise IndexError("Graph sample index must be an integer in [0, len(sampler)).")
        global_target = self.target_nodes[int(index)]
        graph = _sample_subgraph(
            global_target, self.neighborhood_nums, self.article_to_user,
            self.user_to_article, self.max_sampling_iterations,
        )
        sample: dict[str, Any] = {
            "train": self.train, "nodes": graph.nodes,
            "target_node": graph.target_node, "adj": graph.adjacency,
        }
        if self.train:
            positive_items = {item for user in graph.users for item in self.user_to_article[user]}
            # Stable catalog order replaces iteration over an unordered set.
            negative_items = [item for item in self.total_items if item not in positive_items]
            count = len(graph.nodes) - 1
            if count and not negative_items:
                raise ValueError(
                    f"GraphSAGE has no negative article for root index {global_target}: "
                    "sampled users cover the catalog. Use an appropriate larger catalog "
                    "or fewer neighbor attempts; no fallback sampling is applied."
                )
            negatives = np.random.choice(negative_items, count, replace=len(negative_items) < count).tolist() if count else []
            sample["neg_nodes"] = [global_target] + negatives
        return sample
