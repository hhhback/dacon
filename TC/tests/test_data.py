"""Input identity, grouped splits, malformed files, and submission regressions."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import make_submission, read_csv, split_training_frame, validate_groups, validate_ids


class CSVAndIdentityTests(unittest.TestCase):
    def _read_text(self, text: str, **kwargs) -> pd.DataFrame:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data.csv"
            path.write_text(text, encoding="utf-8")
            return read_csv(path, **kwargs)

    def test_literal_na_tokens_and_leading_zeros_are_ids(self) -> None:
        frame = self._read_text(
            "ID,compound,x,critical_temp\nNA,NULL,1,2\nNULL,nan,3,4\nnan,0007,5,6\n0001,NA,7,8\n",
            group_column="compound",
        )
        self.assertEqual(frame["ID"].tolist(), ["NA", "NULL", "nan", "0001"])
        self.assertEqual(frame["compound"].tolist(), ["NULL", "nan", "0007", "NA"])
        self.assertEqual(str(frame["ID"].dtype), "string")
        self.assertEqual(str(frame["compound"].dtype), "string")
        features, targets = split_training_frame(frame, id_column="ID", target_column="critical_temp", group_column="compound")
        self.assertEqual(features.columns.tolist(), ["x"])
        np.testing.assert_array_equal(targets, [2.0, 4.0, 6.0, 8.0])

    def test_numeric_na_tokens_still_are_missing(self) -> None:
        frame = self._read_text("ID,x,critical_temp\nNA,NA,1\nNULL,2,NA\n")
        self.assertTrue(pd.isna(frame.loc[0, "x"]))
        with self.assertRaisesRegex(ValueError, "NaN or infinite"):
            split_training_frame(frame, id_column="ID", target_column="critical_temp")

    def test_blank_identifiers_are_rejected(self) -> None:
        for text, kwargs in (
            ("ID,x\n,1\n", {}),
            ("ID,x\n   ,1\n", {}),
            ("ID,g,x\na,,1\n", {"group_column": "g"}),
            ("ID,g,x\na,   ,1\n", {"group_column": "g"}),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "missing or blank"):
                self._read_text(text, **kwargs)

    def test_groups_may_repeat_but_row_ids_may_not(self) -> None:
        frame = self._read_text("ID,g,x\na,NA,1\nb,NA,2\n", group_column="g")
        groups = validate_groups(frame, group_column="g")
        self.assertEqual(groups.tolist(), ["NA", "NA"])
        groups[0] = "changed"
        self.assertEqual(frame["g"].tolist(), ["NA", "NA"])
        with self.assertRaisesRegex(ValueError, "duplicate IDs"):
            self._read_text("ID,x\nNA,1\nNA,2\n")

    def test_dataframe_identifiers_do_not_coerce_mixed_types(self) -> None:
        for ids in ([1, "1"], [True, False], [1.0, 2.0], [1 + 0j, 2 + 0j], [[1], [2]]):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "uniformly"):
                validate_ids(pd.DataFrame({"ID": ids, "x": [1, 2]}), id_column="ID")
        validate_ids(pd.DataFrame({"ID": pd.Series([1, 2], dtype="Int64")}), id_column="ID")
        with self.assertRaisesRegex(ValueError, "missing or blank"):
            validate_ids(pd.DataFrame({"ID": pd.Series([1, None], dtype="Int64")}), id_column="ID")

    def test_malformed_quotes_are_actionable_value_errors(self) -> None:
        for text in ('ID,x\n"unterminated,1\n', 'ID,x\n"abc"x,1\n'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "Malformed CSV quoting"):
                self._read_text(text)
        frame = self._read_text('ID,x\n"line\nbreak",2\n')
        self.assertEqual(frame.loc[0, "ID"], "line\nbreak")

    def test_wrong_width_and_ambiguous_headers_fail(self) -> None:
        for text, message in (
            ("ID,x\na,1,2\n", "field count mismatch"),
            ("ID,x\na\n", "field count mismatch"),
            ("ID,x,x\na,1,2\n", "duplicate column"),
            ("ID,\na,1\n", "empty column"),
            ("x,y\n1,2\n", "Missing identifier"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                self._read_text(text)

    def test_group_column_must_exist_and_have_a_distinct_role(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing identifier"):
            self._read_text("ID,x\na,1\n", group_column="compound")
        frame = pd.DataFrame({"ID": ["a"], "x": [1], "y": [2]})
        with self.assertRaisesRegex(ValueError, "distinct"):
            split_training_frame(frame, id_column="ID", target_column="y", group_column="ID")
        with self.assertRaisesRegex(ValueError, "Missing group"):
            validate_groups(frame, group_column="compound")

    def test_inference_group_is_optional_but_preserved_when_present(self) -> None:
        no_group = self._read_text("ID,x\nNA,1\n", group_column="compound", require_group=False)
        self.assertEqual(no_group.columns.tolist(), ["ID", "x"])
        with_group = self._read_text("ID,compound,x\n0001,NA,1\n", group_column="compound", require_group=False)
        self.assertEqual(with_group.loc[0, "compound"], "NA")
        with self.assertRaisesRegex(ValueError, "missing or blank"):
            self._read_text("ID,compound,x\n0001,,1\n", group_column="compound", require_group=False)

    def test_bom_headers_and_nondefault_encoding(self) -> None:
        frame = self._read_text("\ufeffID,x\n0001,2\n")
        self.assertEqual(frame["ID"].tolist(), ["0001"])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data.csv"
            path.write_bytes("ID,x\n가,2\n".encode("cp949"))
            self.assertEqual(read_csv(path, encoding="cp949")["ID"].tolist(), ["가"])
            with self.assertRaisesRegex(ValueError, "decode CSV"):
                read_csv(path)


class SubmissionDataTests(unittest.TestCase):
    def test_literal_ids_align_with_template_and_extra_columns(self) -> None:
        test = pd.DataFrame({"ID": ["NA", "nan", "0001"], "x": [1, 2, 3]})
        template = pd.DataFrame({"ID": ["0001", "NA", "nan"], "critical_temp": [0, 0, 0], "comment": ["a", "b", "c"]})
        result = make_submission(test, np.array([10, 20, 30]), id_column="ID", target_column="critical_temp", template=template)
        self.assertEqual(result["critical_temp"].tolist(), [30, 10, 20])
        self.assertEqual(result["comment"].tolist(), ["a", "b", "c"])
        self.assertEqual(template["critical_temp"].tolist(), [0, 0, 0])

    def test_integer_api_ids_match_only_integer_template_ids(self) -> None:
        test = pd.DataFrame({"ID": [1, 2]})
        template = pd.DataFrame({"ID": [2, 1], "y": [0, 0]})
        result = make_submission(test, [10, 20], id_column="ID", target_column="y", template=template)
        self.assertEqual(result["y"].tolist(), [20, 10])
        with self.assertRaisesRegex(ValueError, "ID types must match"):
            make_submission(test, [10, 20], id_column="ID", target_column="y", template=template.assign(ID=["2", "1"]))

    def test_complex_or_string_predictions_are_not_silently_cast(self) -> None:
        frame = pd.DataFrame({"ID": ["a", "b"]})
        for prediction in ([1 + 1j, 2 + 0j], ["1", "2"], [True, False], [1.0, np.inf]):
            with self.subTest(prediction=prediction), self.assertRaises(ValueError):
                make_submission(frame, prediction, id_column="ID", target_column="y")

    def test_target_and_identifier_cannot_overlap(self) -> None:
        with self.assertRaisesRegex(ValueError, "distinct"):
            make_submission(pd.DataFrame({"ID": ["a"]}), [1], id_column="ID", target_column="ID")

    def test_complex_targets_are_not_cast_to_real(self) -> None:
        frame = pd.DataFrame({"ID": ["a"], "x": [1], "y": [2 + 3j]})
        with self.assertRaisesRegex(ValueError, "real numeric"):
            split_training_frame(frame, id_column="ID", target_column="y")


if __name__ == "__main__":
    unittest.main()
