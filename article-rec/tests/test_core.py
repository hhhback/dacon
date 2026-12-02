"""Behavior checks runnable without downloading models or competition data."""

from __future__ import annotations

import importlib.util
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.artifacts import EmbeddingTable, load_embeddings, save_embeddings
from src.data import read_articles, read_history, read_target_users
from src.deepwalk import BestEpochCallback, grouped_adjacency, random_walk
from src.pyg_data import build_graph_arrays
from src.retrieval import ExactIndex, SearchConfig, build_user_vectors, recommend_similar, recommend_users
from src.sampling import ArticleGraphSampler, sample_subgraph
from src.text_embedding import build_text_features

PROJECT = Path(__file__).resolve().parents[1]


class ArtifactAndDataTests(unittest.TestCase):
    def test_artifact_roundtrip_and_id_reorder(self) -> None:
        table = EmbeddingTable(["기사_B", "기사_A"], [[4, 2], [1, 3]], "text", {"pooling": "mean"})
        with tempfile.TemporaryDirectory() as directory:
            path = save_embeddings(table, Path(directory))
            restored = load_embeddings(path)
            self.assertEqual(restored.article_ids, table.article_ids)
            self.assertEqual(restored.metadata, table.metadata)
            np.testing.assert_array_equal(restored.select(["기사_A", "기사_B"]).vectors, [[1, 3], [4, 2]])
            with np.load(path, allow_pickle=False) as stored:
                self.assertNotEqual(stored["article_ids"].dtype.kind, "O")

    def test_invalid_embeddings_are_rejected(self) -> None:
        for ids, vectors in [(["A", "A"], [[1], [2]]), (["A"], [[np.nan]]), (["A"], [[1], [2]])]:
            with self.subTest(ids=ids, vectors=vectors), self.assertRaises(ValueError):
                EmbeddingTable(ids, vectors, "text")

    def test_missing_feature_id_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing article features"):
            EmbeddingTable(["A"], [[1]], "text").select(["B"])

    def test_csv_preserves_leading_zero_ids_duplicate_events_and_user_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.csv"
            path.write_text("userID,articleID\n002,001\n001,003\n002,001\n", encoding="utf-8")
            history = read_history(path)
            self.assertEqual(history["articleID"].tolist(), ["001", "003", "001"])
            self.assertEqual(read_target_users(path), ["002", "001"])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_articles(path)


class NotebookFeatureTests(unittest.TestCase):
    def test_deepwalk_keeps_duplicate_events(self) -> None:
        history = pd.DataFrame({"userID": ["u", "u", "v"], "articleID": ["B", "B", "A"]})
        adjacency = grouped_adjacency(history, "articleID", "userID")
        self.assertEqual(list(adjacency), ["A", "B"])
        self.assertEqual(adjacency["B"], ["u", "u"])

    def test_deepwalk_walks_stay_in_interaction_components(self) -> None:
        article_to_user = {"A": ["u"], "B": ["u"], "C": ["v"]}
        user_to_article = {"u": ["A", "B"], "v": ["C"]}
        random.seed(22)
        walks = random_walk(3, 7, ["A", "B", "C"], article_to_user, user_to_article)
        self.assertEqual(len(walks), 9)
        self.assertTrue(all(len(walk) == 7 for walk in walks))
        self.assertTrue(all(set(walk) <= {"A", "B"} for walk in walks[:6]))
        self.assertEqual(walks[6:], [["C"] * 7] * 3)

    def test_checkpoint_uses_epoch_delta_not_cumulative_loss(self) -> None:
        class LossSource:
            cumulative = 0.0
            saved_at: list[float] = []

            def get_latest_training_loss(self) -> float:
                return self.cumulative

            def save(self, path: str, **kwargs) -> None:
                self.saved_at.append(self.cumulative)

        model = LossSource()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        callback = BestEpochCallback(Path(directory.name) / "unused.model")
        for cumulative in [8.0, 11.0, 15.0]:
            model.cumulative = cumulative
            callback.on_epoch_end(model)
        self.assertEqual(callback.best_epoch, 2)
        self.assertEqual(model.saved_at, [8.0, 11.0])

    def test_text_preserves_author_column_spacing_and_input_order(self) -> None:
        articles = pd.DataFrame({"articleID": ["B", "A"], "userID": ["writer", "author"], "title": [None, "Title"], "body": ["Body", " Text "]})
        self.assertEqual(build_text_features(articles), ["writer  Body", "author Title  Text"])
        self.assertEqual(build_text_features(articles, ["body", "title"]), ["Body", "Text  Title"])

    def test_text_does_not_silently_convert_numeric_fields(self) -> None:
        with self.assertRaises(TypeError):
            build_text_features(pd.DataFrame({"articleID": ["A"], "number": [4]}))

    def test_sparse_subgraph_has_actual_size_and_global_negative_root(self) -> None:
        history = pd.DataFrame({"pre_userID": [0, 0, 1, 1], "pre_articleID": [0, 1, 2, 3]})
        random.seed(3)
        np.random.seed(3)
        sampler = ArticleGraphSampler(history, [0, 1, 2, 3])
        sample = sampler[2]
        self.assertEqual(sample["nodes"][0], 2)
        self.assertEqual(sample["neg_nodes"][0], 2)
        self.assertEqual(sample["adj"].shape, (len(sample["nodes"]),) * 2)
        self.assertEqual(len(sample["neg_nodes"]), len(sample["nodes"]))
        self.assertTrue(set(sample["neg_nodes"][1:]) <= {0, 1})
        np.testing.assert_array_equal(sample["adj"], sample["adj"].T)

    def test_exhausted_negative_pool_raises_without_fallback(self) -> None:
        history = pd.DataFrame({"pre_userID": [0, 0], "pre_articleID": [0, 1]})
        with self.assertRaisesRegex(ValueError, "no negative article"):
            ArticleGraphSampler(history, [0, 1])[0]

    def test_isolated_article_does_not_use_phantom_nodes(self) -> None:
        graph = sample_subgraph(7, (5, 5), {7: [0]}, {0: [7]})
        self.assertEqual(graph.nodes, [7])
        self.assertEqual(graph.adjacency.shape, (1, 1))


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.table = EmbeddingTable(["A", "B", "C", "D", "E", "F"], [[0, 0], [3, 0], [0, 4], [4, 4], [10, 1], [0, 8]], "text")
        self.history = pd.DataFrame({"userID": ["u", "u", "u"], "articleID": ["A", "A", "B"]})

    def test_history_mean_weights_repeated_views(self) -> None:
        users, vectors, _ = build_user_vectors(self.history, self.table)
        self.assertEqual(users, ["u"])
        np.testing.assert_array_equal(vectors, [[1, 0]])

    def test_text_unknown_skip_zero_fallback_and_deepwalk_error(self) -> None:
        history = pd.DataFrame({"userID": ["u", "v"], "articleID": ["B", "missing"]})
        _, vectors, _ = build_user_vectors(history, self.table)
        np.testing.assert_array_equal(vectors, [[3, 0], [0, 0]])
        deepwalk = EmbeddingTable(self.table.article_ids, self.table.vectors, "deepwalk")
        with self.assertRaisesRegex(ValueError, "unknown articles"):
            build_user_vectors(history, deepwalk)

    def test_l2_is_squared_and_does_not_normalize(self) -> None:
        vectors = np.array([[100, 0], [1, 1], [2, 0.2]], dtype=np.float32)
        distances, rows = ExactIndex(vectors, "l2", "numpy").search([[1, 0]], 1)
        self.assertEqual(rows[0, 0], 1)
        self.assertAlmostEqual(distances[0, 0], 1.0)
        _, cosine_rows = ExactIndex(vectors, "cosine", "numpy").search([[1, 0]], 1)
        self.assertEqual(cosine_rows[0, 0], 0)

    def test_k_is_capped_to_available_articles(self) -> None:
        scores, rows = ExactIndex(self.table.vectors, backend="numpy").search([[1, 0]], 50)
        self.assertEqual(rows.shape, (1, 6))
        self.assertTrue((rows >= 0).all())
        self.assertTrue(np.isfinite(scores).all())

    def test_final_submission_includes_seen_items_and_exact_order(self) -> None:
        result = recommend_users(self.history, self.table, SearchConfig(backend="numpy"))
        self.assertEqual(result.columns.tolist(), ["userID", "articleID"])
        self.assertEqual(result["articleID"].tolist(), ["A", "B", "C", "D", "F"])

    def test_candidate_filter_does_not_change_user_vector(self) -> None:
        table = EmbeddingTable(["A", "B", "C"], [[0], [10], [5]], "deepwalk")
        history = pd.DataFrame({"userID": ["u"], "articleID": ["B"]})
        result = recommend_users(history, table, SearchConfig(top_k=1, backend="numpy"), candidate_ids=["A", "C"])
        self.assertEqual(result["articleID"].tolist(), ["C"])

    def test_seen_filter_is_opt_in_and_does_not_backfill(self) -> None:
        with self.assertRaisesRegex(ValueError, "only 0 eligible"):
            recommend_users(self.history, self.table, SearchConfig(top_k=2, candidate_k=2, backend="numpy", exclude_seen=True))
        result = recommend_users(self.history, self.table, SearchConfig(top_k=2, candidate_k=2, backend="numpy", exclude_seen=True, allow_short=True))
        self.assertTrue(result.empty)

    def test_similar_items_include_self_unless_requested(self) -> None:
        self.assertEqual(recommend_similar(self.table, "A", 2, "l2", "numpy")["articleID"].tolist(), ["A", "B"])
        self.assertEqual(recommend_similar(self.table, "A", 2, "l2", "numpy", True)["articleID"].tolist(), ["B", "C"])

    @unittest.skipUnless(importlib.util.find_spec("faiss"), "faiss is not installed")
    def test_real_faiss_and_numpy_agree_for_distinct_scores(self) -> None:
        query = np.array([[1, 0]], dtype=np.float32)
        expected_scores, expected_rows = ExactIndex(self.table.vectors, backend="numpy").search(query, 6)
        scores, rows = ExactIndex(self.table.vectors, backend="faiss").search(query, 6)
        np.testing.assert_array_equal(rows, expected_rows)
        np.testing.assert_allclose(scores, expected_scores, rtol=1e-6)


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn is not installed")
class PyGDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.history = pd.DataFrame({"userID": ["u2", "u1", "u2"], "articleID": ["B", "A", "B"], "userRegion": ["west", "east", "west"], "userCountry": ["US", "KR", "US"]})
        self.features = EmbeddingTable(["A", "B"], [[10, 11, 12, 13], [20, 21, 22, 23]], "text")

    def test_graph_rows_offsets_duplicates_and_all_source_anchors(self) -> None:
        graph = build_graph_arrays(self.history, self.features)
        self.assertEqual(graph.user_ids, ["u2", "u1"])
        self.assertEqual(graph.article_ids, ["B", "A"])
        np.testing.assert_array_equal(graph.x, [[0, 1, 0, 1], [1, 0, 1, 0], [20, 21, 22, 23], [10, 11, 12, 13]])
        np.testing.assert_array_equal(graph.edge_index, [[0, 1, 0], [2, 3, 2]])
        np.testing.assert_array_equal(graph.anchor_nodes, [0, 1, 2, 3])
        self.assertEqual(graph.metadata["zero_in_degree_count"], 2)

    def test_reverse_edges_are_only_added_explicitly(self) -> None:
        graph = build_graph_arrays(self.history, self.features, undirected=True)
        np.testing.assert_array_equal(graph.edge_index[:, 3:], graph.edge_index[::-1, :3])
        self.assertEqual(graph.metadata["zero_in_degree_count"], 0)

    def test_conflicting_user_attributes_are_not_arbitrarily_selected(self) -> None:
        self.history.loc[2, "userCountry"] = "CA"
        with self.assertRaisesRegex(ValueError, "conflicting"):
            build_graph_arrays(self.history, self.features)


class CLITests(unittest.TestCase):
    def test_every_help_command_works_without_model_dependencies(self) -> None:
        commands = [("train.py",), ("inference.py",)]
        commands += [("train.py", method) for method in ["deepwalk", "text", "graphsage", "graphsage-pyg"]]
        commands += [("inference.py", mode) for mode in ["users", "similar"]]
        for command in commands:
            with self.subTest(command=command):
                result = subprocess.run([sys.executable, *command, "--help"], cwd=PROJECT, capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)

    def test_user_inference_cli_and_no_accidental_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            table = EmbeddingTable(["A", "B", "C", "D", "E"], [[0], [1], [2], [3], [4]], "text")
            save_embeddings(table, root / "model")
            history = root / "history.csv"
            history.write_text("userID,articleID\nu,A\n", encoding="utf-8")
            output = root / "submission.csv"
            command = [sys.executable, "inference.py", "users", "--model-dir", str(root / "model"), "--view-log", str(history), "--output", str(output), "--search-backend", "numpy"]
            result = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(pd.read_csv(output)["articleID"].tolist(), ["A", "B", "C", "D", "E"])
            before = output.read_bytes()
            rerun = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, check=False)
            self.assertEqual(rerun.returncode, 2)
            self.assertEqual(output.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
