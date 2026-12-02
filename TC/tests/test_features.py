"""Regression checks against the supplied notebook cells, not invented formulas."""

from __future__ import annotations

import re
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.features import FeatureEngineer


def make_feature_frame(rows: int = 5) -> pd.DataFrame:
    """Build the notebook's physical descriptors, including weighted entropy."""
    rng = np.random.RandomState(17)
    data = {"number_of_elements": np.arange(rows) + 1}
    statistics = ["mean", "wmean", "gmean", "wgmean", "entropy", "wentropy", "range", "wrange", "std", "wstd"]
    descriptors = ["atomic_mass", "fie", "atomic_radius", "Density", "ElectronAffinity", "FusionHeat", "ThermalConductivity", "Valence"]
    for descriptor in descriptors:
        for statistic in statistics:
            data[f"{statistic}_{descriptor}"] = rng.uniform(0.1, 10, rows)
    return pd.DataFrame(data, index=np.arange(rows) * 3)


def literal_notebook_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Execute only the original, supplied feature cells as the test oracle."""
    source_path = Path(__file__).resolve().parents[1] / "source_reference" / "dacon_TC_actual_code.txt"
    source = source_path.read_text(encoding="utf-8").split("=== NOTEBOOK: baseline.ipynb ===", 1)[0]
    blocks = re.split(r"# --- Cell (\d+) ---\n", source)
    cells = {int(blocks[index]): blocks[index + 1] for index in range(1, len(blocks), 2)}
    namespace = {"train": frame.copy(), "test": frame.copy()}
    for cell_index in (6, 8, 10, 12, 14, 16, 17):
        exec(compile(cells[cell_index], f"Feature_Engineering.ipynb:cell-{cell_index}", "exec"), namespace)
    assert_frame_equal(namespace["train"], namespace["test"])
    return namespace["train"]


class FeatureEngineerTests(unittest.TestCase):
    def test_feature_cells_match_literal_source(self) -> None:
        frame = make_feature_frame()
        original = frame.copy(deep=True)
        expected = literal_notebook_features(frame)
        transformer = FeatureEngineer()
        actual = transformer.fit_transform(frame)
        assert_frame_equal(actual, expected)
        assert_frame_equal(frame, original)
        self.assertEqual(actual.shape[1], 133)
        self.assertIn("entropy_fie_Atomic_Interaction_Index", actual)
        self.assertIn("wentropy_fie_Atomic_Interaction_Index", actual)
        np.testing.assert_array_equal(
            actual["entropy_fie_Atomic_Interaction_Index"],
            (frame["entropy_atomic_mass"] + frame["entropy_atomic_mass"]) / (frame["entropy_fie"] + 1e-9),
        )

    def test_training_column_order_controls_positional_pairing(self) -> None:
        frame = make_feature_frame()
        columns = list(frame.columns)
        one = columns.index("mean_ElectronAffinity")
        two = columns.index("wstd_ElectronAffinity")
        columns[one], columns[two] = columns[two], columns[one]
        frame = frame.loc[:, columns]
        assert_frame_equal(FeatureEngineer().fit_transform(frame), literal_notebook_features(frame))

    def test_inference_column_order_is_restored(self) -> None:
        frame = make_feature_frame()
        transformer = FeatureEngineer().fit(frame)
        assert_frame_equal(transformer.transform(frame), transformer.transform(frame.loc[:, frame.columns[::-1]]))

    def test_baseline_product_is_exact_and_index_is_preserved(self) -> None:
        frame = make_feature_frame()
        expected = frame.copy()
        expected["sum_of_mean_atomic_mass"] = frame["number_of_elements"] * frame["mean_atomic_mass"]
        assert_frame_equal(FeatureEngineer("baseline").fit_transform(frame), expected)

    def test_missing_and_extra_columns_fail(self) -> None:
        frame = make_feature_frame()
        transformer = FeatureEngineer().fit(frame)
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            transformer.transform(frame.drop(columns=["mean_Valence"]))
        with self.assertRaisesRegex(ValueError, "extra columns"):
            transformer.transform(frame.assign(unseen=1.0))

    def test_invalid_inputs_fail_without_imputation(self) -> None:
        for value in (np.nan, np.inf, -np.inf):
            frame = make_feature_frame()
            frame.iloc[0, 1] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "NaN or infinite"):
                FeatureEngineer().fit(frame)
        with self.assertRaisesRegex(TypeError, "nonnumeric"):
            FeatureEngineer().fit(pd.DataFrame({"word": ["a"]}))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            FeatureEngineer().fit(pd.DataFrame([[1.0, 2.0]], columns=["x", "x"]))
        with self.assertRaisesRegex(ValueError, "at least one"):
            FeatureEngineer().fit(pd.DataFrame())

    def test_baseline_requires_product_sources(self) -> None:
        with self.assertRaisesRegex(ValueError, "mean_atomic_mass"):
            FeatureEngineer("baseline").fit(pd.DataFrame({"number_of_elements": [2]}))

    def test_transform_requires_fit(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "fitted"):
            FeatureEngineer().transform(make_feature_frame())

    def test_unequal_groups_retain_notebook_zip(self) -> None:
        frame = make_feature_frame().drop(columns=["mean_ElectronAffinity"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            transformer = FeatureEngineer()
            actual = transformer.fit_transform(frame)
        assert_frame_equal(actual, literal_notebook_features(frame))
        self.assertTrue(caught)
        self.assertEqual(transformer.unmatched_groups_[0]["paired_count"], 9)

    def test_zero_denominator_keeps_notebook_epsilon(self) -> None:
        frame = make_feature_frame()
        frame.loc[:, "mean_atomic_radius"] = 0.0
        assert_frame_equal(FeatureEngineer().fit_transform(frame), literal_notebook_features(frame))

    def test_overflow_from_features_is_rejected(self) -> None:
        frame = pd.DataFrame({"number_of_elements": [1e308], "mean_atomic_mass": [1e308]})
        with np.errstate(over="ignore"), self.assertRaisesRegex(ValueError, "Engineered training"):
            FeatureEngineer("baseline").fit(frame)

    def test_integer_products_cannot_silently_wrap(self) -> None:
        for dtype, large in (("int8", 100), ("int64", 2**62), ("uint64", 2**63)):
            frame = pd.DataFrame({
                "number_of_elements": pd.Series([large], dtype=dtype),
                "mean_atomic_mass": pd.Series([4], dtype=dtype),
            })
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "Integer overflow"):
                FeatureEngineer("baseline").fit(frame)
        safe = pd.DataFrame({"number_of_elements": np.array([2, 3], dtype="int16"), "mean_atomic_mass": np.array([4, 5], dtype="int16")})
        expected = safe.copy()
        expected["sum_of_mean_atomic_mass"] = safe["number_of_elements"] * safe["mean_atomic_mass"]
        assert_frame_equal(FeatureEngineer("baseline").fit_transform(safe), expected)

    def test_atomic_integer_sum_cannot_silently_wrap(self) -> None:
        frame = pd.DataFrame({
            "entropy_atomic_mass": [2**62],
            "entropy_atomic_radius": [2],
            "entropy_fie": [3],
        })
        with warnings.catch_warnings(), self.assertRaisesRegex(ValueError, "Integer overflow"):
            warnings.simplefilter("ignore", UserWarning)
            FeatureEngineer().fit(frame)

    def test_failed_refit_clears_previous_fitted_schema(self) -> None:
        frame = make_feature_frame()
        transformer = FeatureEngineer("baseline").fit(frame)
        with self.assertRaises(ValueError):
            transformer.fit(frame.drop(columns="mean_atomic_mass"))
        with self.assertRaisesRegex(RuntimeError, "fitted"):
            transformer.transform(frame)

    def test_complex_input_and_empty_column_name_fail(self) -> None:
        with self.assertRaisesRegex(TypeError, "complex"):
            FeatureEngineer().fit(pd.DataFrame({"x": [1 + 2j]}))
        with self.assertRaisesRegex(TypeError, "nonempty"):
            FeatureEngineer().fit(pd.DataFrame({" ": [1.0]}))


if __name__ == "__main__":
    unittest.main()
