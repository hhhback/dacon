"""Exact case-neighbor exploration preserved from ``knn.ipynb``.

The notebook scales case-mean vectors and searches their unnormalized inner
products with FAISS IndexFlatIP. This module performs the same operation with
NumPy and needs no FAISS installation. It does not predict a growth rate.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

Array = NDArray[np.float32]
RESULT_COLUMNS = ["query_case", "rank", "neighbor_case", "inner_product"]


def _validate_vectors(
    vectors: Any,
    *,
    expected_features: int | None = None,
    allow_empty: bool = False,
) -> Array:
    """Validate a finite matrix using the notebook's float32 representation."""
    try:
        with np.errstate(over="raise", invalid="raise"):
            matrix = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError, FloatingPointError) as exc:
        raise ValueError("vectors must contain finite numeric values representable as float32.") from exc
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError("vectors must have shape (n_cases, n_features), with at least one feature.")
    if len(matrix) == 0 and not allow_empty:
        raise ValueError("At least one training case is required.")
    if expected_features is not None and matrix.shape[1] != expected_features:
        raise ValueError(f"Expected {expected_features} features; received {matrix.shape[1]}.")
    if not np.isfinite(matrix).all():
        raise ValueError("vectors contain NaN or infinite values.")
    return np.ascontiguousarray(matrix)


def _validate_ids(case_ids: Sequence[str], n_cases: int) -> list[str]:
    """Validate identifiers without silently converting missing or numeric IDs."""
    if isinstance(case_ids, (str, bytes)):
        raise ValueError("case_ids must be a sequence of individual string identifiers.")
    try:
        identifiers = list(case_ids)
    except TypeError as exc:
        raise ValueError("case_ids must be a sequence of string identifiers.") from exc
    if len(identifiers) != n_cases:
        raise ValueError(f"Expected {n_cases} case_ids; received {len(identifiers)}.")
    if any(not isinstance(name, str) or not name.strip() for name in identifiers):
        raise ValueError("Every case ID must be a nonempty string.")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("case_ids must contain no duplicates.")
    return identifiers


class CaseNeighborIndex:
    """Retrieve scaled case vectors by descending exact inner product.

    Vector magnitudes are retained: no cosine or L2 normalization is applied.
    A query matching a training case is allowed to retrieve itself, as in the
    original exploration. Equal scores follow training case order. When k is
    larger than the training set, only min(k, n_training_cases) rows are
    returned per query, avoiding FAISS-style missing-neighbor sentinel IDs.

    Args:
        scaler: ``robust`` (the notebook default), ``standard``, ``minmax``,
            or ``none``.
        k: Positive maximum number of neighbors per query case.
    """

    def __init__(self, scaler: str = "robust", k: int = 5) -> None:
        self.scaler = scaler
        self.k = k

    def fit(self, vectors: Any, case_ids: Sequence[str]) -> CaseNeighborIndex:
        """Fit scaling on training case means and retain their transformed vectors.

        Args:
            vectors: Numeric matrix of precomputed case means, shape ``(n, F)``.
            case_ids: Unique identifiers in the same order as the matrix rows.

        Returns:
            This fitted index. It can be serialized with joblib.

        Raises:
            ValueError: Configuration, identifiers, dimensions or values are invalid.
        """
        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k < 1:
            raise ValueError("k must be a positive integer.")
        factories = {
            "robust": RobustScaler,
            "standard": StandardScaler,
            "minmax": MinMaxScaler,
            "none": lambda: None,
        }
        if self.scaler not in factories:
            raise ValueError("scaler must be robust, standard, minmax, or none.")
        matrix = _validate_vectors(vectors)
        identifiers = _validate_ids(case_ids, len(matrix))
        scaler = factories[self.scaler]()
        transformed = scaler.fit_transform(matrix) if scaler is not None else matrix
        transformed = _validate_vectors(transformed)
        self.scaler_ = scaler
        self.vectors_ = transformed.copy()
        self.case_ids_ = identifiers
        self.n_features_in_ = matrix.shape[1]
        self.effective_k_ = min(self.k, len(identifiers))
        return self

    def query(self, vectors: Any, case_ids: Sequence[str]) -> pd.DataFrame:
        """Return ranked neighbors using only the scaler fitted on training data.

        Args:
            vectors: Query case means in the training feature order, shape ``(m, F)``.
            case_ids: Unique query identifiers aligned to matrix rows.

        Returns:
            A DataFrame with ``query_case``, one-based ``rank``, ``neighbor_case``,
            and ``inner_product``. Query order is retained; ranks are sorted
            by descending unnormalized inner product. Empty query input returns
            an empty DataFrame with the same column schema.

        Raises:
            NotFittedError: The training index has not been fitted.
            ValueError: Identifiers, dimensions, values or scores are invalid.
        """
        if not hasattr(self, "vectors_"):
            raise NotFittedError("Call fit before query.")
        matrix = _validate_vectors(
            vectors, expected_features=self.n_features_in_, allow_empty=True
        )
        identifiers = _validate_ids(case_ids, len(matrix))
        if not identifiers:
            return pd.DataFrame({
                "query_case": pd.Series(dtype="object"),
                "rank": pd.Series(dtype="int64"),
                "neighbor_case": pd.Series(dtype="object"),
                "inner_product": pd.Series(dtype="float64"),
            })
        transformed = self.scaler_.transform(matrix) if self.scaler_ is not None else matrix
        transformed = _validate_vectors(transformed, expected_features=self.n_features_in_)
        rows: list[tuple[str, int, str, float]] = []
        # One query at a time bounds temporary score memory by training-set size.
        for case_id, query_vector in zip(identifiers, transformed, strict=True):
            try:
                with np.errstate(over="raise", invalid="raise"):
                    scores = self.vectors_ @ query_vector
            except FloatingPointError as exc:
                raise ValueError("Inner product overflow; reduce the feature magnitudes.") from exc
            if not np.isfinite(scores).all():
                raise ValueError("Inner products contain nonfinite values.")
            nearest = np.argsort(-scores, kind="stable")[:self.effective_k_]
            rows.extend(
                (case_id, rank, self.case_ids_[int(index)], float(scores[index]))
                for rank, index in enumerate(nearest, start=1)
            )
        return pd.DataFrame(rows, columns=RESULT_COLUMNS)
