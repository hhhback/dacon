"""Literal notebook text construction, label encoding and stratified row split."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .config import DEFAULT_SEED, DEFAULT_VALIDATION_SIZE


def custom_tokenzier(corpus_list: Sequence[Sequence[str]], sep_token: str) -> list[str]:
    """Reproduce Cell 6, including its original function-name spelling.

    Args:
        corpus_list: Utterances, speakers and already-stringified dialogue IDs.
        sep_token: Separator from the chosen tokenizer, e.g. ``</s>``.

    Returns:
        Strings after the notebook's two ordered, single-pass replacements.

    Raises:
        ValueError: The separator, column counts, lengths or types are invalid.
    """
    if not isinstance(sep_token, str) or not sep_token:
        raise ValueError("sep_token must be a non-empty string.")
    if len(corpus_list) != 3:
        raise ValueError("Expected utterance, speaker and dialogue columns.")
    if len({len(column) for column in corpus_list}) != 1:
        raise ValueError("Utterance, Speaker and Dialogue_ID lengths must match.")
    if any(not isinstance(text, str) for column in corpus_list for text in column):
        raise ValueError("All text elements must be strings before joining.")
    first_corpus, corpus, last_corpus = corpus_list
    # Keep the notebook's order and exact two replace calls. Do not use strip,
    # regex whitespace normalization, or insert a BOS token here.
    return [
        (first + " " + sep_token + " " + middle + " " + sep_token + " " + last)
        .replace("  ", " ").replace("   ", " ")
        for first, middle, last in zip(first_corpus, corpus, last_corpus)
    ]


def preprocess_frame(
    frame: pd.DataFrame, sep_token: str, require_target: bool = False,
    include_dialogue_id: bool = True,
) -> pd.DataFrame:
    """Construct PP_SEN in source row order without modifying the input frame.

    Args:
        frame: Raw CSV data with Utterance, Speaker and Dialogue_ID columns.
        sep_token: Tokenizer separator; no remote lookup occurs in this function.
        require_target: Include raw Target values in a column named labels.
        include_dialogue_id: Keep the notebook's Dialogue_ID text feature when
            True; when False, omit the final separator and identifier only.

    Returns:
        A fresh RangeIndex DataFrame containing PP_SEN and optionally labels.

    Raises:
        ValueError: Required columns or usable text/target values are missing.

    Dialogue_ID is converted with astype('str'), exactly as in the notebook.
    This also preserves its handling of missing IDs (e.g. NaN becomes 'nan').
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Expected a pandas DataFrame.")
    if not isinstance(include_dialogue_id, bool):
        raise ValueError("include_dialogue_id must be a boolean.")
    if frame.empty:
        raise ValueError("Input contains no data rows.")
    required = ["Utterance", "Speaker", "Dialogue_ID"]
    if require_target:
        required.append("Target")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate input column names are not supported.")
    for column in ("Utterance", "Speaker"):
        bad = [position for position, value in enumerate(frame[column]) if not isinstance(value, str)]
        if bad:
            raise ValueError(
                f"{column} must contain non-null strings; invalid zero-based rows: {bad[:10]}. "
                "Values are not silently filled or coerced."
            )
    if include_dialogue_id:
        corpus = [
            frame["Utterance"].tolist(), frame["Speaker"].tolist(),
            frame["Dialogue_ID"].astype("str").tolist(),
        ]
        texts = custom_tokenzier(corpus, sep_token)
    else:
        if not isinstance(sep_token, str) or not sep_token:
            raise ValueError("sep_token must be a non-empty string.")
        texts = [
            (utterance + " " + sep_token + " " + speaker)
            .replace("  ", " ").replace("   ", " ")
            for utterance, speaker in zip(frame["Utterance"], frame["Speaker"])
        ]
    prepared = pd.DataFrame({"PP_SEN": texts})
    if require_target:
        if frame["Target"].isna().any():
            raise ValueError("Target must not contain missing labels.")
        prepared["labels"] = frame["Target"].to_numpy(copy=True)
    return prepared


def encode_labels(prepared: pd.DataFrame) -> tuple[pd.DataFrame, list[Any]]:
    """Fit LabelEncoder on the complete train Target, preserving class order.

    Returns:
        A copy with integer labels and JSON-compatible classes in encoder order.

    Raises:
        ValueError: Labels are absent, empty, missing or not encodable.
    """
    if prepared.empty or "labels" not in prepared.columns:
        raise ValueError("A non-empty labels column is required for label encoding.")
    if prepared["labels"].isna().any():
        raise ValueError("Labels must not contain missing values.")
    # LabelEncoder can collapse True with 1 or silently coerce heterogeneous
    # values. Reject those ambiguous source schemas before fitting.
    kinds: set[str] = set()
    for value in prepared["labels"].tolist():
        if isinstance(value, (bool, np.bool_)):
            kinds.add("boolean")
        elif isinstance(value, str):
            kinds.add("string")
        elif isinstance(value, (int, float, np.integer, np.floating)):
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                raise ValueError("Label values must be finite.")
            kinds.add("number")
        else:
            raise ValueError("Labels must be scalar strings, booleans, or finite numbers.")
    if len(kinds) != 1:
        raise ValueError("Labels cannot mix strings, booleans, and numeric values.")
    encoder = LabelEncoder()
    try:
        encoder.fit(prepared["labels"].values)
        encoded = prepared.copy()
        encoded["labels"] = encoder.transform(prepared["labels"].values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Labels must have one compatible scalar type: {exc}") from exc
    classes = encoder.classes_.tolist()
    if any(isinstance(value, float) and not np.isfinite(value) for value in classes):
        raise ValueError("Label values must be finite.")
    if any(not isinstance(value, (str, int, float, bool)) for value in classes):
        raise ValueError("Labels must be JSON-compatible strings or numbers.")
    return encoded, classes


def split_prepared(
    encoded: pd.DataFrame,
    validation_size: float = DEFAULT_VALIDATION_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[int]]]:
    """Repeat Cell 8's stratified row split and retain source row positions.

    Args:
        encoded: PP_SEN and integer labels in source order.
        validation_size: Fraction of rows in validation, strictly between 0 and 1.
        seed: sklearn split random_state, not a dialogue-group split seed.

    Returns:
        Training rows, validation rows and their zero-based source positions.

    Raises:
        ValueError: Options, columns or class counts cannot support this split.
    """
    if not isinstance(validation_size, (int, float)) or isinstance(validation_size, bool):
        raise ValueError("validation_size must be a fraction strictly between 0 and 1.")
    if not 0.0 < validation_size < 1.0:
        raise ValueError("validation_size must be strictly between 0 and 1.")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1.")
    if encoded.empty or not {"PP_SEN", "labels"}.issubset(encoded.columns):
        raise ValueError("Non-empty PP_SEN and labels columns are required for splitting.")
    if encoded[["PP_SEN", "labels"]].isna().any().any():
        raise ValueError("PP_SEN and labels must not contain missing values.")
    try:
        train_positions, validation_positions = train_test_split(
            np.arange(len(encoded)), test_size=float(validation_size),
            random_state=seed, stratify=encoded["labels"],
        )
    except ValueError as exc:
        counts = encoded["labels"].value_counts().to_dict()
        raise ValueError(
            "Stratified split failed. Each class needs at least two rows, and both "
            f"partitions must fit every class. Class counts: {counts}. Details: {exc}"
        ) from exc
    indices = {"train": train_positions.tolist(), "validation": validation_positions.tolist()}
    return (
        encoded.iloc[train_positions].reset_index(drop=True).copy(),
        encoded.iloc[validation_positions].reset_index(drop=True).copy(),
        indices,
    )
