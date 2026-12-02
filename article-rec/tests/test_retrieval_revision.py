"""Numerical, memory-bound and streaming regression tests for retrieval."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.artifacts import EmbeddingTable
from src import retrieval
from src.retrieval import (
    ExactIndex, SearchConfig, build_user_vectors, iter_recommend_users,
    recommend_similar, recommend_users,
)


def dense_reference(vectors: np.ndarray, queries: np.ndarray, k: int, metric: str):
    """Independent full-matrix oracle using float64 and score/row ordering."""
    items, queries = vectors.astype(np.float64), queries.astype(np.float64)
    result_scores, result_rows = [], []
    for query in queries:
        if metric == "l2":
            scores = ((items - query) ** 2).sum(axis=1)
        else:
            denominator = np.linalg.norm(items, axis=1) * np.linalg.norm(query)
            scores = np.divide((items * query).sum(axis=1), denominator,
                               out=np.zeros(len(items)), where=denominator > 0)
        order = np.lexsort((np.arange(len(items)), scores if metric == "l2" else -scores))[:k]
        result_scores.append(scores[order])
        result_rows.append(order)
    return np.array(result_scores), np.array(result_rows)


class ExactSearchRevisionTests(unittest.TestCase):
    def test_blocked_search_matches_dense_reference_for_both_metrics(self):
        rng = np.random.default_rng(22)
        vectors = rng.normal(size=(37, 9)).astype(np.float32)
        queries = rng.normal(size=(4, 9)).astype(np.float32)
        vectors[0] = 0
        vectors[11] = vectors[3]
        queries[1] = 0
        for metric in ("l2", "cosine"):
            for k in (1, 8, 100):
                expected_scores, expected_rows = dense_reference(vectors, queries, k, metric)
                for block_size in (1, 4, 11, 4096):
                    with self.subTest(metric=metric, k=k, block_size=block_size):
                        scores, rows = ExactIndex(vectors, metric, "numpy", block_size).search(queries, k)
                        np.testing.assert_array_equal(rows, expected_rows)
                        np.testing.assert_allclose(scores, expected_scores, rtol=2e-15, atol=1e-15)

    def test_boundary_ties_are_row_stable_across_blocks(self):
        vectors = np.tile([[1, 0], [-1, 0], [0, 1]], (19, 1)).astype(np.float32)
        queries = np.array([[0, 0], [1, 0]], dtype=np.float32)
        for metric in ("l2", "cosine"):
            expected_scores, expected_rows = dense_reference(vectors, queries, 9, metric)
            for block_size in (1, 3, 5, 9, 31, 100):
                scores, rows = ExactIndex(vectors, metric, "numpy", block_size).search(queries, 9)
                np.testing.assert_array_equal(rows, expected_rows)
                np.testing.assert_array_equal(scores, expected_scores)

    def test_finite_large_values_do_not_overflow_numpy_distances_or_cosine(self):
        largest = np.finfo(np.float32).max
        vectors = np.array([[largest, 0], [-largest, 0], [0, 0]], dtype=np.float32)
        for metric in ("l2", "cosine"):
            with np.errstate(all="raise"):
                scores, rows = ExactIndex(vectors, metric, "numpy", 1).search(vectors[:1], 3)
            np.testing.assert_array_equal(rows, [[0, 2, 1]])
            self.assertTrue(np.isfinite(scores).all())
            if metric == "l2":
                self.assertGreater(scores[0, -1], np.finfo(np.float32).max)
            else:
                np.testing.assert_allclose(scores, [[1, 0, -1]], atol=1e-15)

    def test_tiny_and_zero_vectors_have_defined_cosine(self):
        tiny = np.nextafter(np.float32(0), np.float32(1))
        vectors = np.array([[tiny, 0], [0, 0], [-tiny, 0]], dtype=np.float32)
        scores, rows = ExactIndex(vectors, "cosine", "numpy", 1).search(vectors[:2], 3)
        np.testing.assert_array_equal(rows, [[0, 1, 2], [0, 1, 2]])
        np.testing.assert_allclose(scores, [[1, 0, -1], [0, 0, 0]], atol=1e-15)
        normalized = retrieval._normalize(vectors, 1)
        np.testing.assert_array_equal(normalized, [[1, 0], [0, 0], [-1, 0]])

    def test_empty_query_k_cap_and_input_arrays_are_unchanged(self):
        vectors = np.array([[100, 0], [1, 1], [2, 0]], dtype=np.float32)
        queries = np.array([[1, 0]], dtype=np.float32)
        before_vectors, before_queries = vectors.copy(), queries.copy()
        for metric in ("l2", "cosine"):
            index = ExactIndex(vectors, metric, "numpy", 2)
            scores, rows = index.search(queries, 50)
            self.assertEqual(scores.shape, (1, 3))
            self.assertEqual(set(rows[0]), {0, 1, 2})
            empty_scores, empty_rows = index.search(np.empty((0, 2)), 50)
            self.assertEqual(empty_scores.shape, (0, 3))
            self.assertEqual(empty_rows.shape, (0, 3))
        np.testing.assert_array_equal(vectors, before_vectors)
        np.testing.assert_array_equal(queries, before_queries)

    def test_invalid_vectors_and_queries_are_rejected_without_casting_away_errors(self):
        invalid = ([[np.nan]], [[np.inf]], [[1e100]], [[1j]], [["1"]], [[True]], [[]], [])
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                ExactIndex(values, backend="numpy")
        index = ExactIndex([[1, 2]], backend="numpy")
        for values in invalid + ([[1]],):
            with self.subTest(query=values), self.assertRaises(ValueError):
                index.search(values, 1)

    def test_count_parameters_reject_floats_booleans_and_nonpositive_values(self):
        invalid = (True, np.bool_(False), 1.0, "2", 0, -1)
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                ExactIndex([[1]], backend="numpy").search([[0]], value)
            with self.assertRaises(ValueError):
                ExactIndex([[1]], backend="numpy", candidate_block_size=value)
            for field in ("top_k", "candidate_k", "query_batch_size", "candidate_block_size"):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    SearchConfig(**{field: value})
        self.assertEqual(ExactIndex([[1]], backend="numpy").search([[0]], np.int64(1))[1].shape, (1, 1))

    def test_work_arrays_and_sorted_sets_are_bounded(self):
        rng = np.random.default_rng(7)
        vectors = rng.normal(size=(503, 13)).astype(np.float32)
        queries = rng.normal(size=(2, 13)).astype(np.float32)
        expected_scores, expected_rows = dense_reference(vectors, queries, 5, "l2")
        subtract, lexsort = np.subtract, np.lexsort
        with patch.object(retrieval.np, "subtract", wraps=subtract) as sub, \
             patch.object(retrieval.np, "lexsort", wraps=lexsort) as sort:
            scores, rows = ExactIndex(vectors, "l2", "numpy", 17).search(queries, 5)
        self.assertGreater(sub.call_count, 2)
        self.assertTrue(all(len(call.args[0]) <= 17 for call in sub.call_args_list))
        self.assertTrue(all(len(call.args[0][0]) <= 5 for call in sort.call_args_list))
        np.testing.assert_array_equal(rows, expected_rows)
        np.testing.assert_allclose(scores, expected_scores)


class StreamingRecommendationTests(unittest.TestCase):
    def setUp(self):
        self.table = EmbeddingTable(["A", "B", "C"], [[0], [10], [5]], "text")
        self.history = pd.DataFrame({"userID": ["u", "u", "u"], "articleID": ["A", "A", "B"]})

    def test_catalog_restriction_does_not_change_duplicate_weighted_history_mean(self):
        users, vectors, _ = build_user_vectors(self.history, self.table)
        self.assertEqual(users, ["u"])
        np.testing.assert_allclose(vectors, [[10 / 3]], rtol=1e-7)
        config = SearchConfig(top_k=1, candidate_k=1, backend="numpy", candidate_block_size=1)
        result = recommend_users(self.history, self.table, config, candidate_ids=["A", "C"])
        self.assertEqual(result["articleID"].tolist(), ["C"])

    def test_exclude_seen_uses_fixed_candidates_and_never_backfills(self):
        history = pd.DataFrame({"userID": ["u"], "articleID": ["A"]})
        config = SearchConfig(top_k=1, candidate_k=1, backend="numpy", exclude_seen=True, allow_short=True)
        self.assertTrue(recommend_users(history, self.table, config).empty)
        with self.assertRaisesRegex(ValueError, "only 0 eligible"):
            recommend_users(history, self.table, SearchConfig(top_k=1, candidate_k=1, backend="numpy", exclude_seen=True))

    def test_unknown_text_events_and_absent_users_keep_zero_policy_with_counts(self):
        history = pd.DataFrame({"userID": ["u"], "articleID": ["unknown"]})
        with self.assertLogs("src.retrieval", level="WARNING") as logs:
            users, vectors, _ = build_user_vectors(history, self.table, ["u", "absent"])
        self.assertEqual(users, ["u", "absent"])
        np.testing.assert_array_equal(vectors, [[0], [0]])
        self.assertIn("Skipped 1 unknown history events", logs.output[0])
        self.assertIn("2 users", logs.output[0])
        self.assertIn("1 absent users", logs.output[0])
        empty = pd.DataFrame(columns=["userID", "articleID"])
        _, vectors, _ = build_user_vectors(empty, self.table, ["absent"])
        np.testing.assert_array_equal(vectors, [[0]])

    def test_iterator_computes_only_current_user_batch(self):
        history = pd.DataFrame({"userID": [f"u{i}" for i in range(7)], "articleID": ["A"] * 7})
        config = SearchConfig(top_k=2, candidate_k=2, backend="numpy", query_batch_size=3)
        order = [f"u{i}" for i in range(6, -1, -1)]
        with patch.object(retrieval, "_user_vectors", wraps=retrieval._user_vectors) as means:
            iterator = iter_recommend_users(history, self.table, config, user_ids=order)
            self.assertEqual(means.call_count, 0)
            first = next(iterator)
            self.assertEqual(means.call_count, 1)
            self.assertEqual(first["userID"].drop_duplicates().tolist(), order[:3])
            batches = [first, *list(iterator)]
            self.assertEqual([len(call.args[0]) for call in means.call_args_list], [3, 3, 1])
        result = pd.concat(batches, ignore_index=True)
        self.assertEqual(result["articleID"].tolist(), ["A", "C"] * 7)
        pd.testing.assert_frame_equal(result, recommend_users(history, self.table, config, order))

    def test_late_deepwalk_error_occurs_on_requested_batch(self):
        table = EmbeddingTable(self.table.article_ids, self.table.vectors, "deepwalk")
        history = pd.DataFrame({"userID": ["u1", "u2"], "articleID": ["A", "unknown"]})
        config = SearchConfig(top_k=1, candidate_k=1, backend="numpy", query_batch_size=1)
        iterator = iter_recommend_users(history, table, config)
        self.assertEqual(next(iterator)["userID"].tolist(), ["u1"])
        with self.assertRaisesRegex(ValueError, "unknown articles"):
            next(iterator)
        with self.assertRaisesRegex(ValueError, "known history"):
            build_user_vectors(self.history, table, ["absent"])

    def test_heavy_history_has_bounded_gathers_and_finite_weighted_mean(self):
        class TrackedArray(np.ndarray):
            def __getitem__(self, key):
                if isinstance(key, list):
                    gathers.append(len(key))
                return super().__getitem__(key)
        largest = np.finfo(np.float32).max
        table = EmbeddingTable(["A", "B"], [[largest, 1], [-largest, 3]], "text")
        history = pd.DataFrame({"userID": ["u"] * 15000, "articleID": ["A"] * 10000 + ["B"] * 5000})
        gathers = []
        with patch.object(table, "vectors", table.vectors.view(TrackedArray)):
            _, vectors, _ = build_user_vectors(history, table)
        self.assertGreater(len(gathers), 1)
        self.assertLessEqual(max(gathers), retrieval._HISTORY_BLOCK_SIZE)
        self.assertTrue(np.isfinite(vectors).all())
        np.testing.assert_allclose(vectors, [[float(largest) / 3, 5 / 3]], rtol=1e-7)

    def test_bad_history_target_candidate_and_query_ids_are_not_stringified(self):
        for invalid in (None, np.nan, pd.NA, True, "  ", ["nested"]):
            history = pd.DataFrame({"userID": [invalid], "articleID": ["A"]})
            with self.subTest(history_id=invalid), self.assertRaises(ValueError):
                build_user_vectors(history, self.table)
            with self.assertRaises(ValueError):
                build_user_vectors(self.history, self.table, [invalid])
            with self.assertRaises(ValueError):
                recommend_similar(self.table, invalid, 1, "l2", "numpy")
        config = SearchConfig(top_k=1, backend="numpy")
        for candidates in (["A", "A"], ["unknown"], [None], []):
            with self.subTest(candidates=candidates), self.assertRaises(ValueError):
                recommend_users(self.history, self.table, config, candidate_ids=candidates)
        with self.assertRaises(ValueError):
            build_user_vectors(self.history, self.table, ["u", "u"])

    def test_similar_search_retains_self_option_and_block_argument(self):
        result = recommend_similar(self.table, "A", 10, "l2", "numpy", True, 1)
        self.assertEqual(result["articleID"].tolist(), ["C", "B"])
        np.testing.assert_array_equal(result["squared_l2_distance"], [25, 100])


if __name__ == "__main__":
    unittest.main()
