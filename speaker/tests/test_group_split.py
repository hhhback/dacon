"""Dialogue-disjoint split guarantees and explicit legacy compatibility."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from src.preprocessing import encode_labels, preprocess_frame, split_prepared
from src.splitting import audit_split, dialogue_groups, split_grouped


def source_frame(group_sizes: list[int] | None = None) -> pd.DataFrame:
    """Build mixed-label dialogues; every default dialogue has both classes."""
    if group_sizes is None:
        group_sizes = [4] * 12
    rows = []
    for group, size in enumerate(group_sizes):
        for offset in range(size):
            rows.append({
                "Utterance": f"dialogue {group} utterance {offset}",
                "Speaker": f"speaker_{offset % 3}",
                "Dialogue_ID": f"d{group:02d}",
                "Target": "happy" if offset % 2 else "sad",
            })
    return pd.DataFrame(rows)


def prepared_source(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Use production text/label preparation but independently known IDs."""
    encoded, _ = encode_labels(preprocess_frame(frame, "</s>", require_target=True))
    return encoded, dialogue_groups(frame)


class GroupSplitTests(unittest.TestCase):
    """Check group membership rather than merely exercising split code."""

    def test_groups_are_disjoint_complete_and_row_order_is_stable(self) -> None:
        encoded, groups = prepared_source(source_frame())
        train, validation, indices, report = split_grouped(encoded, groups, validation_size=0.25, seed=17)
        training_groups = {groups[index] for index in indices["train"]}
        validation_groups = {groups[index] for index in indices["validation"]}

        self.assertEqual(training_groups & validation_groups, set())
        self.assertEqual(training_groups | validation_groups, set(groups))
        self.assertEqual(sorted(indices["train"] + indices["validation"]), list(range(len(encoded))))
        self.assertEqual(indices["train"], sorted(indices["train"]))
        self.assertEqual(indices["validation"], sorted(indices["validation"]))
        pd.testing.assert_frame_equal(train, encoded.iloc[indices["train"]].reset_index(drop=True))
        pd.testing.assert_frame_equal(validation, encoded.iloc[indices["validation"]].reset_index(drop=True))
        self.assertEqual(set(train["labels"]), set(encoded["labels"]))
        self.assertEqual(set(validation["labels"]), set(encoded["labels"]))
        self.assertEqual(report["group_overlap_count"], 0)
        self.assertEqual(report["group_counts"], {"full": 12, "train": 9, "validation": 3})

    def test_same_seed_reproduces_indices_selection_and_report(self) -> None:
        encoded, groups = prepared_source(source_frame([3, 4, 8, 5, 10, 4, 6, 3]))
        first = split_grouped(encoded, groups, validation_size=0.3, seed=1011, candidates=40)
        second = split_grouped(encoded, groups, validation_size=0.3, seed=1011, candidates=40)
        self.assertEqual(first[2], second[2])
        self.assertEqual(first[3], second[3])
        pd.testing.assert_frame_equal(first[0], second[0])
        pd.testing.assert_frame_equal(first[1], second[1])

    def test_unequal_group_sizes_report_actual_row_fraction(self) -> None:
        encoded, groups = prepared_source(source_frame([2, 2, 2, 30]))
        train, validation, indices, report = split_grouped(encoded, groups, validation_size=0.25, seed=3)
        self.assertEqual(report["requested_fraction_unit"], "unique_dialogue_groups")
        self.assertEqual(report["actual_validation_group_fraction"], 0.25)
        self.assertEqual(report["actual_validation_row_fraction"], len(validation) / len(encoded))
        self.assertNotEqual(report["actual_validation_row_fraction"], 0.25)
        self.assertEqual(len(train) + len(validation), len(encoded))
        self.assertEqual(report["requested_validation_group_count"], 1)

    def test_rare_class_in_only_one_dialogue_is_rejected(self) -> None:
        frame = source_frame()
        frame.loc[frame["Dialogue_ID"] == "d00", "Target"] = "rare"
        encoded, groups = prepared_source(frame)
        with self.assertRaisesRegex(ValueError, "at least two distinct dialogue groups"):
            split_grouped(encoded, groups)

    def test_bounded_search_failure_never_falls_back_to_rows(self) -> None:
        frame = source_frame([2] * 6)
        frame["Target"] = [f"class_{group // 2}" for group in range(6) for _ in range(2)]
        encoded, groups = prepared_source(frame)
        # Each class spans two groups, but one held-out group cannot cover all
        # three classes. Error wording must not overstate search completeness.
        with self.assertRaisesRegex(ValueError, "Bounded group search.*does not prove"):
            split_grouped(encoded, groups, validation_size=0.1, candidates=10)

    def test_invalid_group_values_and_too_few_groups_are_rejected(self) -> None:
        encoded, groups = prepared_source(source_frame())
        for bad_groups in (["one"] * len(groups), groups[:-1], [None] + groups[1:], [" "] + groups[1:]):
            with self.subTest(groups=bad_groups[:2]), self.assertRaises(ValueError):
                split_grouped(encoded, bad_groups)

    def test_invalid_fractions_seeds_and_candidate_counts_are_rejected(self) -> None:
        encoded, groups = prepared_source(source_frame([2, 2]))
        for fraction in (0, 1, -0.2, math.nan, math.inf, True, 0.99):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                split_grouped(encoded, groups, validation_size=fraction)
        for seed in (-1, 2**32, 1.5, True):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                split_grouped(encoded, groups, validation_size=0.5, seed=seed)
        for candidates in (0, -1, 10001, 1.5, True):
            with self.subTest(candidates=candidates), self.assertRaises(ValueError):
                split_grouped(encoded, groups, validation_size=0.5, candidates=candidates)

    def test_two_mixed_label_dialogues_can_form_smallest_valid_split(self) -> None:
        encoded, groups = prepared_source(source_frame([2, 2]))
        train, validation, indices, report = split_grouped(encoded, groups, validation_size=0.5)
        self.assertEqual((len(train), len(validation)), (2, 2))
        self.assertEqual(report["group_overlap_count"], 0)
        self.assertTrue(report["full_row_coverage"])

    def test_audit_detects_leakage_in_legacy_row_split(self) -> None:
        encoded, groups = prepared_source(source_frame())
        _, _, indices = split_prepared(encoded, validation_size=0.25, seed=1011)
        report = audit_split(encoded, groups, indices, require_disjoint=False)
        self.assertGreater(report["group_overlap_count"], 0)
        with self.assertRaisesRegex(ValueError, "Dialogue leakage"):
            audit_split(encoded, groups, indices)

    def test_audit_rejects_corrupted_positions_and_missing_class_coverage(self) -> None:
        encoded, groups = prepared_source(source_frame())
        _, _, indices, _ = split_grouped(encoded, groups, validation_size=0.25)
        corrupt = {key: value.copy() for key, value in indices.items()}
        corrupt["train"][0] = corrupt["validation"][0]
        with self.assertRaises(ValueError):
            audit_split(encoded, groups, corrupt)
        for value in ([], [-1], [len(encoded)], [0.5], [True], [0, 0]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                audit_split(encoded, groups, {"train": value, "validation": indices["validation"]})
        incomplete = {"train": indices["train"][1:], "validation": indices["validation"]}
        with self.assertRaisesRegex(ValueError, "cover every source row"):
            audit_split(encoded, groups, incomplete)


class GroupIdentityAndFeatureTests(unittest.TestCase):
    """Validate raw identity while preserving the original text feature."""

    def test_dialogue_strings_use_original_astype_and_missing_values_fail(self) -> None:
        frame = source_frame([2, 2])
        frame["Dialogue_ID"] = pd.Series([1, "1", "01", " d "], dtype=object)
        self.assertEqual(dialogue_groups(frame), ["1", "1", "01", " d "])
        for value in (None, np.nan, "", "  ", math.inf, ["nested"]):
            broken = frame.copy()
            broken.loc[0, "Dialogue_ID"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                dialogue_groups(broken)

    def test_excluding_dialogue_id_changes_only_last_feature_and_is_explicit(self) -> None:
        frame = pd.DataFrame({"Utterance": ["  hello  world"], "Speaker": ["A  B"], "Dialogue_ID": [7]})
        original = preprocess_frame(frame, "</s>")
        excluded = preprocess_frame(frame, "</s>", include_dialogue_id=False)
        self.assertEqual(original.iloc[0, 0], " hello world </s> A B </s> 7")
        self.assertEqual(excluded.iloc[0, 0], " hello world </s> A B")

    def test_label_type_mixtures_are_rejected_before_ambiguous_encoding(self) -> None:
        for values in ([True, 1], [False, 0.0], ["0", 0], ["a", 1.2]):
            prepared = pd.DataFrame({"PP_SEN": ["a", "b"], "labels": pd.Series(values, dtype=object)})
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "cannot mix"):
                encode_labels(prepared)
        encoded, classes = encode_labels(pd.DataFrame({"PP_SEN": ["a", "b"], "labels": [True, False]}))
        self.assertEqual(classes, [False, True])
        self.assertEqual(encoded["labels"].tolist(), [1, 0])

    def test_encoded_labels_must_not_be_fractional_nonconsecutive_or_boolean(self) -> None:
        encoded, groups = prepared_source(source_frame())
        for values in ([0.5] * len(encoded), [3] * len(encoded), [True] * len(encoded)):
            broken = encoded.copy()
            broken["labels"] = values
            with self.subTest(first=values[0]), self.assertRaises(ValueError):
                split_grouped(broken, groups)


if __name__ == "__main__":
    unittest.main()
