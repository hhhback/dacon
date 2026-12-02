"""Deterministic dialogue-disjoint holdout selection and partition auditing.

GroupShuffleSplit samples a fixed fraction of unique dialogue groups, not an
exact fraction of rows. A bounded search ranks class-complete candidates using
only group membership and label distributions, never fitted-model scores.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import DEFAULT_SEED, DEFAULT_VALIDATION_SIZE


def dialogue_groups(frame: pd.DataFrame) -> list[str]:
    """Return the same stringified Dialogue_ID used by the text constructor.

    Args:
        frame: Raw train data in source row order.

    Returns:
        One nonempty identifier string per input row. Values are not stripped,
        lowercased, or parsed a second time.

    Raises:
        ValueError: IDs are missing, non-scalar, non-finite, or blank. Missing
            IDs cannot be safely interpreted as independent dialogue groups.
    """
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("A non-empty source DataFrame is required for dialogue grouping.")
    if not frame.columns.is_unique or "Dialogue_ID" not in frame.columns:
        raise ValueError("One Dialogue_ID column is required for dialogue grouping.")
    values = frame["Dialogue_ID"]
    if values.isna().any():
        raise ValueError("Dialogue_ID contains missing values; repair group identity before splitting.")
    for position, value in enumerate(values):
        if not isinstance(value, (str, int, float, bool, np.integer, np.floating, np.bool_)):
            raise ValueError(f"Dialogue_ID must be scalar; invalid zero-based row {position}.")
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            raise ValueError(f"Dialogue_ID must be finite; invalid zero-based row {position}.")
    groups = values.astype("str").tolist()
    if any(not value.strip() for value in groups):
        raise ValueError("Dialogue_ID contains empty or whitespace-only identifiers.")
    return groups


def _validated_inputs(encoded: pd.DataFrame, groups: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Validate positional groups and consecutive LabelEncoder output IDs."""
    if not isinstance(encoded, pd.DataFrame) or encoded.empty:
        raise ValueError("A non-empty encoded DataFrame is required.")
    if not encoded.columns.is_unique or not {"PP_SEN", "labels"}.issubset(encoded.columns):
        raise ValueError("Unique PP_SEN and labels columns are required.")
    if any(not isinstance(value, str) for value in encoded["PP_SEN"]):
        raise ValueError("PP_SEN must contain non-null strings.")
    values = encoded["labels"].tolist()
    if any(isinstance(value, (bool, np.bool_)) for value in values):
        raise ValueError("Encoded class IDs must be integers, not booleans.")
    if any(not isinstance(value, (int, np.integer)) for value in values):
        raise ValueError("Encoded class IDs must be finite non-negative integers.")
    if any(int(value) < 0 or int(value) >= len(encoded) for value in values):
        raise ValueError("Encoded class IDs lie outside the possible LabelEncoder range.")
    labels = np.asarray(values, dtype=np.int64)
    unique_labels = np.unique(labels)
    if not np.array_equal(unique_labels, np.arange(len(unique_labels))):
        raise ValueError("Encoded class IDs must be consecutive from zero.")
    if isinstance(groups, (str, bytes)):
        raise ValueError("groups must contain one string per source row.")
    group_values = list(groups)
    if len(group_values) != len(encoded):
        raise ValueError("There must be one dialogue group per source row.")
    if any(not isinstance(value, str) or not value.strip() for value in group_values):
        raise ValueError("Group IDs must be non-null, nonblank strings.")
    return labels, np.asarray(group_values, dtype=object)


def _class_counts(labels: np.ndarray, num_classes: int) -> dict[str, int]:
    """Return JSON-safe counts indexed by encoded label ID."""
    counts = np.bincount(labels, minlength=num_classes)
    return {str(index): int(count) for index, count in enumerate(counts)}


def _class_group_counts(labels: np.ndarray, groups: np.ndarray, num_classes: int) -> dict[str, int]:
    """Count distinct groups containing each class without a dense group matrix."""
    return {
        str(index): len(set(groups[labels == index].tolist()))
        for index in range(num_classes)
    }


def _positions(value: Any, name: str, row_count: int) -> np.ndarray:
    """Require integer source positions without silently truncating floats."""
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) == 0:
        raise ValueError(f"{name} indices must be a non-empty sequence.")
    if any(isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)) for item in value):
        raise ValueError(f"{name} indices must contain integer row positions.")
    if any(int(item) < 0 or int(item) >= row_count for item in value):
        raise ValueError(f"{name} indices lie outside the source rows.")
    positions = np.asarray(value, dtype=np.int64)
    if len(np.unique(positions)) != len(positions):
        raise ValueError(f"{name} indices contain duplicate row positions.")
    return positions


def audit_split(
    encoded: pd.DataFrame,
    groups: Sequence[str],
    indices: Mapping[str, Sequence[int]],
    require_disjoint: bool = True,
) -> dict[str, Any]:
    """Validate an exhaustive row partition and measure dialogue overlap.

    Args:
        encoded: Full encoded source table, before splitting.
        groups: Dialogue strings in the same source row order.
        indices: ``train`` and ``validation`` source-position arrays.
        require_disjoint: Raise for overlapping dialogue groups. False permits
            an explicit legacy row-split audit but never overlapping rows.

    Returns:
        JSON-safe row/group/class counts, overlap examples, coverage and actual
        validation fractions. Every class must occur in both partitions.

    Raises:
        ValueError: The partition is incomplete, duplicated, out of bounds,
            class-incomplete, or contains forbidden dialogue overlap.
    """
    labels, group_values = _validated_inputs(encoded, groups)
    if not isinstance(require_disjoint, bool):
        raise ValueError("require_disjoint must be boolean.")
    if not isinstance(indices, Mapping) or set(indices) != {"train", "validation"}:
        raise ValueError("Split indices must contain exactly train and validation.")
    train = _positions(indices["train"], "train", len(encoded))
    validation = _positions(indices["validation"], "validation", len(encoded))
    if np.intersect1d(train, validation).size:
        raise ValueError("The same source row appears in train and validation.")
    if len(train) + len(validation) != len(encoded):
        raise ValueError("Split indices must cover every source row exactly once.")
    train_groups = set(group_values[train].tolist())
    val_groups = set(group_values[validation].tolist())
    overlap = sorted(train_groups & val_groups)
    if require_disjoint and overlap:
        raise ValueError(f"Dialogue leakage detected: {len(overlap)} groups overlap; examples={overlap[:10]}.")
    num_classes = len(np.unique(labels))
    full_counts = np.bincount(labels, minlength=num_classes)
    train_counts = np.bincount(labels[train], minlength=num_classes)
    validation_counts = np.bincount(labels[validation], minlength=num_classes)
    if np.any(train_counts == 0) or np.any(validation_counts == 0):
        raise ValueError("Every label class must occur in both training and validation.")
    full_proportions = full_counts / len(encoded)
    train_tv = float(0.5 * np.abs(train_counts / len(train) - full_proportions).sum())
    validation_tv = float(0.5 * np.abs(validation_counts / len(validation) - full_proportions).sum())
    all_groups = set(group_values.tolist())
    return {
        "row_counts": {"full": len(encoded), "train": len(train), "validation": len(validation)},
        "group_counts": {"full": len(all_groups), "train": len(train_groups), "validation": len(val_groups)},
        "row_overlap_count": 0,
        "group_overlap_count": len(overlap),
        "group_overlap_examples": overlap[:10],
        "full_row_coverage": True,
        "all_classes_in_train": True,
        "all_classes_in_validation": True,
        "actual_validation_row_fraction": len(validation) / len(encoded),
        "actual_validation_group_fraction": len(val_groups) / len(all_groups),
        "class_counts": {
            "full": _class_counts(labels, num_classes),
            "train": _class_counts(labels[train], num_classes),
            "validation": _class_counts(labels[validation], num_classes),
        },
        "class_group_counts": {
            "full": _class_group_counts(labels, group_values, num_classes),
            "train": _class_group_counts(labels[train], group_values[train], num_classes),
            "validation": _class_group_counts(labels[validation], group_values[validation], num_classes),
        },
        "class_total_variation": {"train": train_tv, "validation": validation_tv},
    }


def split_grouped(
    encoded: pd.DataFrame,
    groups: Sequence[str],
    validation_size: float = DEFAULT_VALIDATION_SIZE,
    seed: int = DEFAULT_SEED,
    candidates: int = 128,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[int]], dict[str, Any]]:
    """Choose a deterministic, class-complete dialogue-disjoint holdout.

    Args:
        encoded: Full PP_SEN and encoded labels in source row order.
        groups: One nonblank Dialogue_ID string per source row.
        validation_size: Fraction of unique groups sampled for validation;
            sklearn rounds the count up. Row fraction is approximate.
        seed: GroupShuffleSplit random_state in [0, 2**32 - 1].
        candidates: Number of candidate group partitions to examine, 1..10000.

    Returns:
        Training and validation tables in original relative row order, source
        positions, and an audit/selection report. The candidate objective is
        abs(validation_row_fraction - requested_fraction) plus one half of
        the sum of train/validation total-variation distances from full-source
        class proportions. Ties use row-fraction error, validation TV, train
        TV, and finally the first candidate. Scores use no model predictions.

    Raises:
        ValueError: Invalid options, fewer than two groups, a class confined
            to one group, or no class-complete candidate in this bounded search.
            Search failure is not proof that no possible split exists.
    """
    if isinstance(validation_size, bool) or not isinstance(validation_size, (int, float)) or not 0 < validation_size < 1:
        raise ValueError("validation_size must be a finite fraction strictly between 0 and 1.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1.")
    if isinstance(candidates, bool) or not isinstance(candidates, int) or not 1 <= candidates <= 10000:
        raise ValueError("candidates must be an integer between 1 and 10000.")
    labels, group_values = _validated_inputs(encoded, groups)
    group_count = len(set(group_values.tolist()))
    if group_count < 2:
        raise ValueError("Dialogue-disjoint validation requires at least two distinct groups.")
    validation_group_count = math.ceil(float(validation_size) * group_count)
    if validation_group_count >= group_count:
        raise ValueError("validation_size rounds up to all groups, leaving no training group; reduce it.")
    num_classes = len(np.unique(labels))
    groups_per_class = _class_group_counts(labels, group_values, num_classes)
    confined_classes = [class_id for class_id, count in groups_per_class.items() if count < 2]
    if confined_classes:
        raise ValueError(
            "Each class needs at least two distinct dialogue groups for class-complete validation; "
            f"classes confined to one group: {confined_classes}. Add independent groups or revise "
            "the evaluation design; no row-split fallback is performed."
        )
    full_proportions = np.bincount(labels, minlength=num_classes) / len(encoded)
    splitter = GroupShuffleSplit(n_splits=candidates, test_size=float(validation_size), random_state=seed)
    best_key: tuple[float, float, float, float] | None = None
    best_positions: tuple[np.ndarray, np.ndarray] | None = None
    selected_candidate = 0
    valid_candidates = 0
    for candidate_number, (train, validation) in enumerate(splitter.split(encoded, labels, group_values), start=1):
        train_counts = np.bincount(labels[train], minlength=num_classes)
        validation_counts = np.bincount(labels[validation], minlength=num_classes)
        if np.any(train_counts == 0) or np.any(validation_counts == 0):
            continue
        valid_candidates += 1
        row_error = abs(len(validation) / len(encoded) - float(validation_size))
        train_tv = float(0.5 * np.abs(train_counts / len(train) - full_proportions).sum())
        validation_tv = float(0.5 * np.abs(validation_counts / len(validation) - full_proportions).sum())
        score = row_error + 0.5 * (train_tv + validation_tv)
        key = (score, row_error, validation_tv, train_tv)
        if best_key is None or key < best_key:
            best_key = key
            best_positions = (np.sort(train), np.sort(validation))
            selected_candidate = candidate_number
    if best_positions is None or best_key is None:
        raise ValueError(
            f"Bounded group search examined {candidates} candidates but found no split with every "
            "class in both partitions. This does not prove that a feasible split is impossible. "
            "Increase --split-candidates, adjust --validation-size, or supply more independent "
            "dialogues; no row-split fallback is performed."
        )
    train, validation = best_positions
    indices = {"train": train.tolist(), "validation": validation.tolist()}
    report = audit_split(encoded, group_values.tolist(), indices, require_disjoint=True)
    report.update({
        "strategy": "group",
        "algorithm": "GroupShuffleSplit_bounded_class_distribution_search",
        "seed": seed,
        "requested_validation_fraction": float(validation_size),
        "requested_fraction_unit": "unique_dialogue_groups",
        "requested_validation_group_count": validation_group_count,
        "candidates_evaluated": candidates,
        "class_complete_candidates": valid_candidates,
        "selected_candidate_1based": selected_candidate,
        "selection_score": best_key[0],
        "validation_row_fraction_error": best_key[1],
        "selection_formula": "row_fraction_error + 0.5 * (train_class_TV + validation_class_TV)",
        "tie_break": "row_fraction_error, validation_class_TV, train_class_TV, first_candidate",
        "row_order": "original_relative_order",
    })
    return (
        encoded.iloc[train].reset_index(drop=True).copy(),
        encoded.iloc[validation].reset_index(drop=True).copy(),
        indices,
        report,
    )
