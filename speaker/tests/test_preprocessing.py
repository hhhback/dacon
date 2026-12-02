"""Offline regression tests for the supplied notebook's preprocessing semantics."""

from __future__ import annotations

import unittest

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.preprocessing import encode_labels, preprocess_frame, split_prepared


def make_frame(rows: int = 24) -> pd.DataFrame:
    """Return a small balanced source table with deliberately unsorted labels."""
    return pd.DataFrame(
        {
            "Utterance": [f"Sentence {index}" for index in range(rows)],
            "Speaker": [f"speaker_{index % 3}" for index in range(rows)],
            "Dialogue_ID": [index // 3 for index in range(rows)],
            "Target": ["joy" if index % 2 else "anger" for index in range(rows)],
        }
    )


class TextPreparationTests(unittest.TestCase):
    """Protect spacing, field order, raw labels and source row ordering."""

    def test_exact_notebook_spacing_and_numeric_dialogue_ids(self) -> None:
        source = pd.DataFrame(
            {
                "Utterance": [
                    "Hello",
                    "  leading  and   inner    gaps  ",
                    "six      gaps",
                    "tabs\tstay\nand newlines",
                    "",
                ],
                "Speaker": ["A", "B  B", "C", "D", "E"],
                "Dialogue_ID": [17, -2, 3, 4, 0],
                "Target": ["joy", "sad", "joy", "sad", "joy"],
            }
        )
        expected = [
            "Hello </s> A </s> 17",
            " leading and  inner  gaps  </s> B B </s> -2",
            "six gaps </s> C </s> 3",
            "tabs\tstay\nand newlines </s> D </s> 4",
            " </s> E </s> 0",
        ]
        before = source.copy(deep=True)

        actual = preprocess_frame(source, "</s>", require_target=True)

        self.assertEqual(actual["PP_SEN"].tolist(), expected)
        self.assertEqual(actual["labels"].tolist(), source["Target"].tolist())
        self.assertEqual(actual.columns.tolist(), ["PP_SEN", "labels"])
        pd.testing.assert_frame_equal(source, before)

    def test_custom_separator_and_inference_without_target(self) -> None:
        source = make_frame(4).drop(columns="Target")
        actual = preprocess_frame(source, "[SEP]")
        self.assertEqual(actual.columns.tolist(), ["PP_SEN"])
        self.assertEqual(actual.iloc[0]["PP_SEN"], "Sentence 0 [SEP] speaker_0 [SEP] 0")
        self.assertEqual(len(actual), len(source))

    def test_duplicate_rows_are_retained_in_original_order(self) -> None:
        source = pd.concat([make_frame(2), make_frame(2)], ignore_index=True)
        actual = preprocess_frame(source, "</s>", require_target=True)
        self.assertEqual(len(actual), 4)
        self.assertEqual(actual["PP_SEN"].iloc[:2].tolist(), actual["PP_SEN"].iloc[2:].tolist())

    def test_missing_required_columns_raise_value_error(self) -> None:
        for column in ("Utterance", "Speaker", "Dialogue_ID", "Target"):
            with self.subTest(column=column), self.assertRaises(ValueError):
                preprocess_frame(make_frame().drop(columns=column), "</s>", require_target=True)

    def test_empty_source_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            preprocess_frame(make_frame().iloc[:0], "</s>", require_target=True)

    def test_missing_required_text_or_target_raises_value_error(self) -> None:
        for column in ("Utterance", "Speaker", "Target"):
            source = make_frame()
            source.loc[0, column] = None
            with self.subTest(column=column), self.assertRaises(ValueError):
                preprocess_frame(source, "</s>", require_target=True)

    def test_non_string_utterance_is_not_silently_coerced(self) -> None:
        source = make_frame()
        source.loc[0, "Utterance"] = 123
        with self.assertRaises(ValueError):
            preprocess_frame(source, "</s>", require_target=True)


class LabelAndSplitTests(unittest.TestCase):
    """Compare public outputs with independent sklearn reference operations."""

    def test_label_encoding_matches_original_labelencoder(self) -> None:
        prepared = preprocess_frame(make_frame(), "</s>", require_target=True)
        before = prepared.copy(deep=True)
        reference = LabelEncoder().fit(prepared["labels"].values)

        encoded, classes = encode_labels(prepared)

        self.assertEqual(classes, reference.classes_.tolist())
        self.assertEqual(encoded["labels"].tolist(), reference.transform(prepared["labels"].values).tolist())
        self.assertEqual(encoded["PP_SEN"].tolist(), prepared["PP_SEN"].tolist())
        pd.testing.assert_frame_equal(prepared, before)

    def test_split_membership_and_order_match_original_sklearn_call(self) -> None:
        prepared = preprocess_frame(make_frame(), "</s>", require_target=True)
        encoded, _ = encode_labels(prepared)
        reference_train, reference_validation = train_test_split(
            list(range(len(encoded))),
            test_size=0.25,
            random_state=1011,
            stratify=encoded["labels"],
        )

        train, validation, indices = split_prepared(encoded, validation_size=0.25, seed=1011)

        self.assertEqual(indices["train"], reference_train)
        self.assertEqual(indices["validation"], reference_validation)
        pd.testing.assert_frame_equal(
            train.reset_index(drop=True), encoded.iloc[reference_train].reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            validation.reset_index(drop=True), encoded.iloc[reference_validation].reset_index(drop=True)
        )
        self.assertFalse(set(indices["train"]) & set(indices["validation"]))
        self.assertEqual(sorted(indices["train"] + indices["validation"]), list(range(len(encoded))))

    def test_same_seed_reproduces_split(self) -> None:
        encoded, _ = encode_labels(preprocess_frame(make_frame(), "</s>", require_target=True))
        first = split_prepared(encoded, validation_size=0.25, seed=1011)
        second = split_prepared(encoded, validation_size=0.25, seed=1011)
        self.assertEqual(first[2], second[2])
        pd.testing.assert_frame_equal(first[0], second[0])
        pd.testing.assert_frame_equal(first[1], second[1])

    def test_validation_size_must_be_strictly_between_zero_and_one(self) -> None:
        encoded, _ = encode_labels(preprocess_frame(make_frame(), "</s>", require_target=True))
        for size in (0.0, 1.0, -0.1, 1.1):
            with self.subTest(validation_size=size), self.assertRaises(ValueError):
                split_prepared(encoded, validation_size=size, seed=1011)

    def test_rare_class_produces_clear_error_instead_of_changing_split(self) -> None:
        source = make_frame()
        source.loc[0, "Target"] = "singleton"
        encoded, _ = encode_labels(preprocess_frame(source, "</s>", require_target=True))
        with self.assertRaises(ValueError):
            split_prepared(encoded, validation_size=0.25, seed=1011)


if __name__ == "__main__":
    unittest.main()
