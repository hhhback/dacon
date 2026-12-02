"""Original cosine-retrieval baseline and answer-vector submission logic."""

from __future__ import annotations

import random
import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .common import ANSWER_COLUMNS, QUESTION_COLUMNS, TextEncoder
from .common import require_columns, require_text


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return notebook cosine similarity, including its zero-norm policy."""
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (norm_a * norm_b)) if norm_a and norm_b else 0.0


def best_match(query: np.ndarray, candidates: np.ndarray) -> tuple[int, float]:
    """Keep row zero if no score exceeds zero; keep the first positive tie."""
    best_index, best_score = 0, 0.0
    for index, candidate in enumerate(candidates):
        score = cosine_similarity(query, candidate)
        if score > best_score:
            best_index, best_score = index, score
    return best_index, best_score


class EmbeddingRetriever:
    """Retrieve one random original answer per selected question segment.

    Args:
        train: Raw Q&A training rows with two questions and five answers.
        encoder: SentenceTransformer-compatible encoder.
        seed: Optional local random seed. None preserves unseeded behavior.
    """

    def __init__(
        self, train: pd.DataFrame, encoder: TextEncoder, seed: int | None = None
    ) -> None:
        require_text(train, QUESTION_COLUMNS + ANSWER_COLUMNS)
        if train.empty:
            raise ValueError("Training data must not be empty.")
        self.train = train.reset_index(drop=True).copy()
        self.encoder = encoder
        self.rng = random if seed is None else random.Random(seed)
        self.question_vectors = {
            column: np.stack([encoder.encode(text) for text in self.train[column]])
            for column in QUESTION_COLUMNS
        }

    def predict_answers(self, questions: Sequence[str]) -> list[str]:
        """Split on [?!.], keep at most two matches, and concatenate answers.

        Whitespace is not stripped. Q1 wins Q1/Q2 score ties. A question
        with no nonempty segments raises instead of broadcasting a scalar.
        """
        answers = []
        for question in questions:
            if not isinstance(question, str):
                raise ValueError("Questions must be non-null strings.")
            parts = [part for part in re.split(r"[?!.]", question) if len(part) > 0]
            if not parts:
                raise ValueError(f"Question has no searchable segment: {question!r}")
            vectors = [self.encoder.encode(part) for part in parts]
            matches = {
                column: [best_match(vector, self.question_vectors[column]) for vector in vectors]
                for column in QUESTION_COLUMNS
            }
            selected = []
            for q1, q2 in zip(matches[QUESTION_COLUMNS[0]][:2], matches[QUESTION_COLUMNS[1]][:2]):
                index = q1[0] if q1[1] >= q2[1] else q2[0]
                answer_column = ANSWER_COLUMNS[self.rng.randint(0, 4)]
                selected.append(self.train.at[index, answer_column])
            answers.append("".join(selected))
        return answers


def encode_answers(answers: Sequence[str], encoder: TextEncoder) -> np.ndarray:
    """Encode one string at a time into a full vector, never a scalar."""
    if not answers:
        raise ValueError("Answers must not be empty.")
    vectors = [np.asarray(encoder.encode(answer)) for answer in answers]
    if any(vector.ndim != 1 for vector in vectors):
        raise ValueError("Encoding a string must return a one-dimensional vector.")
    return np.stack(vectors)


def make_submission(
    template: pd.DataFrame, test: pd.DataFrame, vectors: np.ndarray
) -> pd.DataFrame:
    """Align vectors to template IDs and validate the submission dimensions.

    Args:
        template: Sample submission containing id and vector columns.
        test: Test rows in the same order as vectors.
        vectors: Two-dimensional answer embeddings.

    Returns:
        A submission in the template's original row and column order.
    """
    require_columns(template, ("id",))
    require_columns(test, ("id",))
    for frame in (template, test):
        if frame["id"].isna().any() or not frame["id"].is_unique:
            raise ValueError("Submission and test IDs must be non-null and unique.")
    vector_columns = [column for column in template.columns if column != "id"]
    if vectors.ndim != 2 or vectors.shape != (len(test), len(vector_columns)):
        raise ValueError("Embedding shape does not match test rows/template columns.")
    order = pd.Index(test["id"]).get_indexer(template["id"])
    if len(template) != len(test) or (order < 0).any():
        raise ValueError("Submission and test must contain the same IDs.")
    result = pd.DataFrame(vectors[order], columns=vector_columns)
    result.insert(0, "id", template["id"].to_numpy())
    return result.loc[:, template.columns]
