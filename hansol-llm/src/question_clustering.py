"""Preserve the accident notebook's embedding/similarity exploration.

The source never fits KMeans or applies its declared weights. This module
therefore exports per-field similarities, without inventing cluster labels.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_MODEL = "ibm-granite/granite-embedding-107m-multilingual"
FIELDS = ("사고원인", "공종", "작업프로세스", "인적사고", "물적사고", "장소", "사고객체", "부위")
REQUIRED = ("인적사고", "공종", "사고객체", "작업프로세스", "사고원인")
TARGET = "재발방지대책 및 향후조치계획"
WEIGHTS = dict(zip(FIELDS, (0.45, 0.15, 0.05, 0.05, 0.05, 0.05, 0.15, 0.05)))


class Encoder(Protocol):
    """Minimal SentenceTransformer-compatible interface for offline testing."""

    def encode(self, sentences: list[str], *, convert_to_numpy: bool) -> np.ndarray:
        """Encode the ordered input sentences."""
        ...


@dataclass
class QuestionAnalysis:
    """Preprocessed rows, field embeddings and unweighted train similarities."""

    train: pd.DataFrame
    test: pd.DataFrame
    train_vectors: dict[str, np.ndarray]
    test_vectors: dict[str, np.ndarray]
    similarities: dict[str, np.ndarray]
    length_stats: dict[str, float]


def prepare_frames(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the original, different train/test missing-value rules.

    Args:
        train: Construction-accident training rows, including the target.
        test: Construction-accident test rows; this is not the Hansol QA schema.

    Returns:
        Copies preserving row order and the surviving training index.
    """
    for name, frame, columns in (("train", train, (*FIELDS, TARGET)), ("test", test, FIELDS)):
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")
    train, test = train.copy(), test.copy()
    train["물적사고"] = train["물적사고"].fillna("없음")
    train = train.dropna(subset=list(REQUIRED)).copy()
    test["물적사고"] = test["물적사고"].fillna("없음")
    test[list(REQUIRED)] = test[list(REQUIRED)].fillna("")
    for name, frame, columns in (("train", train, (*FIELDS, TARGET)), ("test", test, FIELDS)):
        for column in columns:
            if not frame[column].map(lambda value: isinstance(value, str)).all():
                raise ValueError(f"{name}.{column}: expected strings after original preprocessing")
    if train.empty or test.empty:
        raise ValueError("Both train and test must contain rows after preprocessing")
    train["plan_length"] = train[TARGET].apply(len)
    return train, test


def analyze_questions(train: pd.DataFrame, test: pd.DataFrame, encoder: Encoder) -> QuestionAnalysis:
    """Compute the eight field embeddings and train/train cosine matrices.

    Args:
        train: Raw construction-accident training rows.
        test: Raw construction-accident test rows.
        encoder: A loaded SentenceTransformer or compatible test double.

    Returns:
        The notebook's results. WEIGHTS are deliberately not multiplied in.
    """
    train, test = prepare_frames(train, test)
    train_vectors = {
        field: np.asarray(encoder.encode(train[field].tolist(), convert_to_numpy=True))
        for field in FIELDS
    }
    test_vectors = {
        field: np.asarray(encoder.encode(test[field].tolist(), convert_to_numpy=True))
        for field in FIELDS
    }
    similarities = {field: cosine_similarity(train_vectors[field]) for field in FIELDS}
    lengths = train["plan_length"]
    stats = {"mean": float(lengths.mean()), "variance": float(lengths.var()), "median": float(lengths.median())}
    return QuestionAnalysis(train, test, train_vectors, test_vectors, similarities, stats)


def save_analysis(
    result: QuestionAnalysis, output_dir: str | Path, model_name: str = DEFAULT_MODEL
) -> None:
    """Save row-aligned CSV/NPZ results and JSON metadata to an explicit directory."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    result.train.to_csv(directory / "train_preprocessed.csv", index=False, encoding="utf-8-sig")
    result.test.to_csv(directory / "test_preprocessed.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(directory / "train_embeddings.npz", **result.train_vectors)
    np.savez_compressed(directory / "test_embeddings.npz", **result.test_vectors)
    np.savez_compressed(directory / "similarities.npz", **result.similarities)
    metadata: dict[str, Any] = {
        "embedding_model": model_name,
        "fields": FIELDS, "weights_declared_but_not_applied": WEIGHTS,
        "train_row_index": result.train.index.tolist(),
        "test_row_index": result.test.index.tolist(),
        "plan_length": {key: value if np.isfinite(value) else None for key, value in result.length_stats.items()},
        "variance_ddof": 1, "clustering_fitted": False,
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    """Run the preserved analysis on caller-provided CSV files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--test-csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    import torch
    from sentence_transformers import SentenceTransformer

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    encoder = SentenceTransformer(args.model, device=device)
    result = analyze_questions(pd.read_csv(args.train_csv), pd.read_csv(args.test_csv), encoder)
    save_analysis(result, args.output_dir, args.model)


if __name__ == "__main__":
    main()
