"""Tests for exact, unnormalized inner-product case retrieval."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import RobustScaler

from src.neighbors import CaseNeighborIndex, RESULT_COLUMNS


class CaseNeighborTests(unittest.TestCase):
    """Verify retrieval semantics rather than approximating a growth predictor."""

    def test_inner_product_is_not_cosine_similarity(self) -> None:
        vectors = np.array([[1.0, 0.0], [10.0, 10.0]], dtype=np.float32)
        model = CaseNeighborIndex(scaler="none", k=2).fit(vectors, ["aligned", "large"])
        result = model.query([[1.0, 0.0]], ["query"])
        self.assertEqual(result["neighbor_case"].tolist(), ["large", "aligned"])
        self.assertEqual(result["inner_product"].tolist(), [10.0, 1.0])
        # Cosine would rank aligned first; no normalization must be introduced.
        cosine = vectors[:, 0] / np.linalg.norm(vectors, axis=1)
        self.assertEqual(int(np.argmax(cosine)), 0)

    def test_robust_scaler_and_roundtrip_match_manual_scores(self) -> None:
        vectors = np.array([[1.0, 2.0], [3.0, 0.0], [9.0, 5.0]], dtype=np.float32)
        queries = np.array([[5.0, 1.0], [2.0, 8.0]], dtype=np.float32)
        model = CaseNeighborIndex(k=2).fit(vectors, ["CASE_01", "CASE_02", "CASE_03"])
        result = model.query(queries, ["TEST_01", "TEST_02"])
        scaler = RobustScaler().fit(vectors)
        manual_scores = scaler.transform(queries) @ scaler.transform(vectors).T
        for row_index, query in enumerate(["TEST_01", "TEST_02"]):
            expected_ids = np.argsort(-manual_scores[row_index], kind="stable")[:2]
            found = result[result["query_case"] == query]
            self.assertEqual(found["neighbor_case"].tolist(), [model.case_ids_[index] for index in expected_ids])
            np.testing.assert_allclose(found["inner_product"], manual_scores[row_index, expected_ids])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "neighbors.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
            pd.testing.assert_frame_equal(restored.query(queries, ["TEST_01", "TEST_02"]), result)

    def test_stable_ties_k_cap_and_source_copy(self) -> None:
        vectors = np.ones((3, 2), dtype=np.float32)
        model = CaseNeighborIndex(scaler="none", k=9).fit(vectors, ["C", "A", "B"])
        vectors[:] = 100.0
        result = model.query([[1.0, 1.0]], ["query"])
        self.assertEqual(result["neighbor_case"].tolist(), ["C", "A", "B"])
        self.assertEqual(result["rank"].tolist(), [1, 2, 3])
        self.assertEqual(result["inner_product"].tolist(), [2.0, 2.0, 2.0])
        pd.testing.assert_frame_equal(model.query([[1.0, 1.0]], ["query"]), result)

    def test_empty_queries_preserve_schema(self) -> None:
        model = CaseNeighborIndex().fit([[1, 2]], ["train"])
        result = model.query(np.empty((0, 2)), [])
        self.assertEqual(result.columns.tolist(), RESULT_COLUMNS)
        self.assertEqual(len(result), 0)

    def test_invalid_shapes_values_ids_and_configuration(self) -> None:
        with self.assertRaises(NotFittedError):
            CaseNeighborIndex().query([[1, 2]], ["q"])
        for k in (0, -1, True, 1.5):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "positive integer"):
                CaseNeighborIndex(k=k).fit([[1, 2]], ["case"])
        with self.assertRaisesRegex(ValueError, "scaler"):
            CaseNeighborIndex(scaler="cosine").fit([[1, 2]], ["case"])
        with self.assertRaisesRegex(ValueError, "shape"):
            CaseNeighborIndex().fit([1, 2], ["case"])
        with self.assertRaisesRegex(ValueError, "training case"):
            CaseNeighborIndex().fit(np.empty((0, 2)), [])
        with self.assertRaisesRegex(ValueError, "NaN"):
            CaseNeighborIndex().fit([[np.nan, 2]], ["case"])
        with self.assertRaisesRegex(ValueError, "duplicates"):
            CaseNeighborIndex().fit([[1, 2], [2, 3]], ["case", "case"])
        with self.assertRaisesRegex(ValueError, "Expected 1 case_ids"):
            CaseNeighborIndex().fit([[1, 2]], [])
        with self.assertRaisesRegex(ValueError, "nonempty string"):
            CaseNeighborIndex().fit([[1, 2]], [""])
        model = CaseNeighborIndex().fit([[1, 2]], ["case"])
        with self.assertRaisesRegex(ValueError, "Expected 2 features"):
            model.query([[1, 2, 3]], ["query"])
        with self.assertRaisesRegex(ValueError, "Expected 1 case_ids"):
            model.query([[1, 2]], [])


if __name__ == "__main__":
    unittest.main()
