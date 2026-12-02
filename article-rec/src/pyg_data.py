"""Prepare the article notebook's bipartite graph without importing PyTorch.

The source creates one user-feature row per interaction but gives users unique
node IDs. This module repairs that row mismatch and rejects ambiguous user
attributes. Edge direction is preserved unless ``undirected=True`` is explicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .artifacts import EmbeddingTable
from .utils import normalize_ids


@dataclass
class PyGGraphArrays:
    """Node features, graph edges, and stable external-ID mappings.

    Attributes:
        user_ids: Users in first-observed order, occupying the first nodes.
        article_ids: Viewed articles in first-observed order, after users.
        x: Region/country one-hot user features followed by article features.
        edge_index: Directed source/destination edges; duplicates are retained.
        anchor_nodes: Every graph node, matching the source sampler's seed set.
        metadata: Feature categories and explicitly applied correctness repairs.
    """

    user_ids: list[str]
    article_ids: list[str]
    x: np.ndarray
    edge_index: np.ndarray
    anchor_nodes: np.ndarray
    metadata: dict[str, Any]


def build_graph_arrays(
    history: pd.DataFrame,
    features: EmbeddingTable,
    *,
    undirected: bool = False,
) -> PyGGraphArrays:
    """Build the notebook's user/article graph with correct node alignment.

    Args:
        history: Interaction rows containing userID, articleID, userRegion,
            and userCountry. Repeated interactions remain repeated edges.
        features: Article text embeddings keyed by article ID.
        undirected: If true, explicitly append reverse edges. The default
            keeps the source's user-to-article direction.

    Returns:
        Arrays ready for ``torch_geometric.data.Data`` and neighbor sampling.

    Raises:
        ValueError: Missing or conflicting user features, missing article
            embeddings, or one-hot features wider than article embeddings.

    Notes:
        A directed user-to-article graph gives user nodes no incoming
        neighbors. All nodes nevertheless remain training anchors, as in
        the source. The random-walk dependency retains its own zero-degree
        behavior; this preparation step neither filters seeds nor substitutes
        positive examples. The zero-in-degree count is recorded as metadata.
    """
    from sklearn.preprocessing import OneHotEncoder

    if not isinstance(history, pd.DataFrame) or not history.columns.is_unique:
        raise ValueError("PyG history must be a DataFrame with unique column names.")
    if not isinstance(undirected, bool):
        raise ValueError("undirected must be a bool.")
    required = ["userID", "articleID", "userRegion", "userCountry"]
    missing_columns = [column for column in required if column not in history]
    if missing_columns:
        raise ValueError(f"PyG history is missing columns: {missing_columns}")
    if history.empty:
        raise ValueError("PyG training requires at least one interaction.")
    if history[required].isna().any().any():
        raise ValueError("PyG user IDs, article IDs, regions and countries must be non-null.")
    for column in ("userRegion", "userCountry"):
        if any(not pd.api.types.is_scalar(value) or (isinstance(value, str) and not value.strip())
               for value in history[column]):
            raise ValueError(f"PyG {column} must contain nonblank scalar categories.")

    history = history[required].copy()
    history["userID"] = normalize_ids(history["userID"].tolist(), "userID")
    history["articleID"] = normalize_ids(history["articleID"].tolist(), "articleID")
    user_ids = history["userID"].unique().tolist()
    article_ids = history["articleID"].unique().tolist()
    user_map = {user_id: index for index, user_id in enumerate(user_ids)}
    article_map = {
        article_id: index + len(user_ids)
        for index, article_id in enumerate(article_ids)
    }

    cardinalities = history.groupby("userID", sort=False)[
        ["userRegion", "userCountry"]
    ].nunique(dropna=False)
    conflicts = cardinalities.index[(cardinalities > 1).any(axis=1)].tolist()
    if conflicts:
        raise ValueError(
            "Each PyG user needs one region/country pair; resolve conflicting "
            f"history rows for users {conflicts[:5]} before training."
        )
    users = history.drop_duplicates("userID").set_index("userID").loc[user_ids]

    feature_map = {
        str(article_id): index for index, article_id in enumerate(features.article_ids)
    }
    missing_articles = [article_id for article_id in article_ids if article_id not in feature_map]
    if missing_articles:
        raise ValueError(
            "Missing PyG text embeddings for history articles: "
            f"{missing_articles[:5]} ({len(missing_articles)} total)."
        )
    article_features = np.asarray(
        features.vectors[[feature_map[article_id] for article_id in article_ids]],
        dtype=np.float32,
    )
    if article_features.ndim != 2 or not article_features.shape[1] or not np.isfinite(article_features).all():
        raise ValueError("PyG article features must be a finite nonempty matrix.")
    region_encoder = OneHotEncoder(dtype=np.float32)
    country_encoder = OneHotEncoder(dtype=np.float32)
    region_features = region_encoder.fit_transform(users[["userRegion"]]).tocoo()
    country_features = country_encoder.fit_transform(users[["userCountry"]]).tocoo()
    one_hot_width = region_features.shape[1] + country_features.shape[1]
    padding = article_features.shape[1] - one_hot_width
    if padding < 0:
        raise ValueError(
            f"User one-hot width {one_hot_width} exceeds article feature "
            f"width {article_features.shape[1]}; no feature projection is added."
        )
    # Only the final dense matrix is needed by SAGEConv. Sparse one-hot inputs
    # avoid separate dense region/country/concatenation/padding copies.
    x = np.zeros((len(user_ids) + len(article_ids), article_features.shape[1]), dtype=np.float32)
    x[region_features.row, region_features.col] = region_features.data
    x[country_features.row, region_features.shape[1] + country_features.col] = country_features.data
    x[len(user_ids):] = article_features
    edge_index = np.asarray(
        [
            history["userID"].map(user_map).tolist(),
            history["articleID"].map(article_map).tolist(),
        ],
        dtype=np.int64,
    )
    if undirected:
        edge_index = np.concatenate([edge_index, edge_index[::-1]], axis=1)
    incoming_counts = np.bincount(edge_index[1], minlength=len(x))
    anchor_nodes = np.arange(len(x), dtype=np.int64)

    metadata: dict[str, Any] = {
        "edge_direction": "bidirectional" if undirected else "user_to_article",
        "user_feature_rows": "one_per_unique_user",
        "anchor_policy": "all_nodes",
        "anchor_count": int(len(anchor_nodes)),
        "zero_in_degree_count": int(np.count_nonzero(incoming_counts == 0)),
        "total_node_count": int(len(x)),
        "edge_count": int(edge_index.shape[1]),
        "article_node_offset": len(user_ids),
        "article_feature_dim": int(article_features.shape[1]),
        "user_one_hot_dim": int(region_features.shape[1] + country_features.shape[1]),
        "region_categories": [str(value) for value in region_encoder.categories_[0]],
        "country_categories": [str(value) for value in country_encoder.categories_[0]],
        "repairs": [
            "Align one user-feature row with each unique user node.",
            "Use the supplied article-feature width for zero padding (source: 384).",
        ],
    }
    return PyGGraphArrays(user_ids, article_ids, x, edge_index, anchor_nodes, metadata)
