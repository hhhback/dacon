"""Regression tests for graph validation, layout, sampling and projection work."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts import EmbeddingTable
from src.ogb_scratch import load_ogb_products
from src.pyg_data import build_graph_arrays
from src.sampling import ArticleGraphSampler, group_edges, sample_subgraph


class GraphSamplingRevisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.history = pd.DataFrame({"pre_userID": [0, 0], "pre_articleID": [20, 3]})

    def test_bad_counts_rejected_without_silent_integer_truncation(self) -> None:
        for counts in ((), (0,), (True,), (1.5,), "5", None):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                sample_subgraph(0, counts, {0: [0]}, {0: [0]})
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                sample_subgraph(0, (1,), {0: [0]}, {0: [0]}, max_sampling_iterations=limit)

    def test_dangling_references_and_unknown_target_rejected(self) -> None:
        cases = [
            (7, {0: []}, {}), (0, {0: [1]}, {}),
            (0, {0: [0]}, {0: [0, 9]}),
            (0, {0: [0], 1: []}, {0: [0, 1]}),
            (0, {0: [True]}, {1: [0]}), (0, {0: None}, {}),
        ]
        for target, nodes, users in cases:
            with self.subTest(nodes=nodes, users=users), self.assertRaises(ValueError):
                sample_subgraph(target, (1,), nodes, users)

    def test_expansion_cap_is_exact_and_preserves_valid_topology(self) -> None:
        nodes = {index: [0] for index in range(12)}
        random.seed(22)
        with self.assertLogs("src.sampling", level="WARNING"):
            graph = sample_subgraph(0, (2, 2, 2), nodes, {0: list(nodes)}, max_sampling_iterations=1)
        self.assertEqual(len(graph.nodes), 3)
        self.assertEqual(graph.adjacency.shape, (3, 3))
        self.assertEqual(int(graph.adjacency.sum()), 4)
        np.testing.assert_array_equal(graph.adjacency, graph.adjacency.T)

    def test_explicit_isolated_article_is_valid(self) -> None:
        graph = sample_subgraph(7, (2,), {7: []}, {})
        self.assertEqual(graph.nodes, [7])
        self.assertEqual(graph.users, [])
        np.testing.assert_array_equal(graph.adjacency, [[0]])

    def test_catalog_membership_uniqueness_and_index_bounds(self) -> None:
        for catalog in ([3], [3, 20, 20], [3, -20], [3, 20.5], [], None):
            with self.subTest(catalog=catalog), self.assertRaises(ValueError):
                ArticleGraphSampler(self.history, catalog)
        sampler = ArticleGraphSampler(self.history, [3, 20, 30])
        for index in (-1, 2, True, 0.5):
            with self.subTest(index=index), self.assertRaises(IndexError):
                sampler[index]

    def test_negative_pool_uses_stable_catalog_order_and_original_membership(self) -> None:
        sampler = ArticleGraphSampler(self.history, [20, 3, 70, 1, 45], (1,))
        random.seed(22)
        np.random.seed(99)
        sample = sampler[1]  # sorted target index 1 labels article 20.
        expected = np.random.RandomState(99).choice([70, 1, 45], 1, replace=False).tolist()
        self.assertEqual(sample["neg_nodes"], [20] + expected)
        self.assertEqual(sample["nodes"], [20, 3])

    def test_indexed_history_rejects_missing_columns_and_invalid_ids(self) -> None:
        for bad in (None, -1, True, 1.5, "1"):
            history = self.history.copy()
            history["pre_userID"] = pd.Series([bad, 0], dtype=object)
            with self.subTest(value=bad), self.assertRaises(ValueError):
                group_edges(history, "pre_articleID", "pre_userID")
        with self.assertRaises(ValueError):
            ArticleGraphSampler(pd.DataFrame({"x": [1]}), [1])


class PyGDataRevisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.history = pd.DataFrame({
            "userID": ["U2", "U1", "U2", "U3"],
            "articleID": ["A2", "A1", "A1", "A3"],
            "userRegion": ["bb", "aa", "bb", "aa"],
            "userCountry": ["KR", "US", "KR", "KR"],
        })
        self.features = EmbeddingTable(
            ["A3", "A2", "A1"], np.arange(18, dtype=np.float32).reshape(3, 6), "text",
        )

    def test_sparse_one_hot_assembly_matches_original_dense_layout(self) -> None:
        from sklearn.preprocessing import OneHotEncoder
        graph = build_graph_arrays(self.history, self.features)
        users = self.history.drop_duplicates("userID")
        region = OneHotEncoder().fit_transform(users[["userRegion"]]).toarray()
        country = OneHotEncoder().fit_transform(users[["userCountry"]]).toarray()
        expected_users = np.pad(np.hstack([region, country]), ((0, 0), (0, 2)))
        expected = np.vstack([expected_users, self.features.vectors[[1, 2, 0]]]).astype(np.float32)
        np.testing.assert_array_equal(graph.x, expected)
        np.testing.assert_array_equal(graph.edge_index, [[0, 1, 0, 2], [3, 4, 4, 5]])
        np.testing.assert_array_equal(graph.anchor_nodes, np.arange(6))
        self.assertEqual(graph.metadata["anchor_policy"], "all_nodes")
        self.assertEqual(graph.metadata["zero_in_degree_count"], 3)
        self.assertTrue(graph.x.flags.c_contiguous)

    def test_id_and_boolean_option_validation(self) -> None:
        for invalid in (None, " ", True, ["U2"]):
            history = self.history.copy()
            history["userID"] = pd.Series([invalid, "U1", "U2", "U3"], dtype=object)
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                build_graph_arrays(history, self.features)
        with self.assertRaises(ValueError):
            build_graph_arrays(self.history, self.features, undirected=1)
        literal = self.history.replace({"userID": {"U2": "NULL"}})
        self.assertEqual(build_graph_arrays(literal, self.features).user_ids[0], "NULL")

    def test_conflicting_categories_and_missing_article_features_fail(self) -> None:
        conflict = self.history.copy()
        conflict.loc[2, "userRegion"] = "changed"
        with self.assertRaisesRegex(ValueError, "conflicting"):
            build_graph_arrays(conflict, self.features)
        with self.assertRaisesRegex(ValueError, "Missing PyG text"):
            build_graph_arrays(self.history, self.features.select(["A2", "A1"]))
        narrow = EmbeddingTable(["A1", "A2", "A3"], np.ones((3, 2)), "text")
        with self.assertRaisesRegex(ValueError, "exceeds"):
            build_graph_arrays(self.history, narrow)


class OGBValidationTests(unittest.TestCase):
    def test_invalid_settings_fail_before_optional_import_or_download(self) -> None:
        for kwargs in ({"batch_size": True}, {"batch_size": 1.5}, {"num_workers": -1}, {"seed": 2**32}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                load_ogb_products(Path("unused-dataset"), **kwargs)
        for root in (None, " "):
            with self.subTest(root=root), self.assertRaises(ValueError):
                load_ogb_products(root)
        with tempfile.NamedTemporaryFile() as existing_file, self.assertRaises(ValueError):
            load_ogb_products(Path(existing_file.name))


@unittest.skipUnless(importlib.util.find_spec("torch") is not None,
                     "PyTorch absent: genuine projection/autograd equivalence was not executed.")
class GraphProjectionRevisionTests(unittest.TestCase):
    def test_gathered_projection_matches_full_catalog_loss_gradients_and_prediction(self) -> None:
        import torch
        from src.graphsage import MyModel
        torch.manual_seed(22)
        optimized = MyModel(5, 8, 2).double()
        reference = copy.deepcopy(optimized)
        feature = torch.randn(20, 5, dtype=torch.double, requires_grad=True)
        old_feature = feature.detach().clone().requires_grad_(True)
        pos = torch.tensor([[4, 9, 11], [11, 3, 0]])
        neg = torch.tensor([[4, 17, 17], [11, 7, 0]])
        mask = torch.tensor([[True, True, True], [True, True, False]])
        adj = torch.tensor([[[0, 1, 1], [1, 0, 0], [1, 0, 0]],
                            [[0, 1, 0], [1, 0, 0], [0, 0, 0]]], dtype=torch.double)
        targets = torch.tensor([0, 0])
        projected_rows = []
        hook = optimized.W.register_forward_hook(lambda module, inputs, output: projected_rows.append(inputs[0].shape[0]))
        loss = optimized(pos, neg, targets, adj, feature, mask)
        hook.remove()
        full = reference.W(old_feature)
        positive = reference.graph_sage(pos, adj, full, mask)
        negative = reference.graph_sage(neg, adj, full, mask)
        roots = positive[torch.arange(2), targets].unsqueeze(1)
        old_loss = (-torch.log(torch.sigmoid((roots * positive).sum(2)) + 1e-9)
                    - torch.log(torch.sigmoid((-roots * negative).sum(2)) + 1e-9)).masked_select(mask).mean()
        torch.testing.assert_close(loss, old_loss, rtol=1e-10, atol=1e-12)
        loss.backward()
        old_loss.backward()
        for parameter, old_parameter in zip(optimized.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, old_parameter.grad, rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(feature.grad, old_feature.grad, rtol=1e-9, atol=1e-11)
        self.assertEqual(projected_rows, [len(torch.unique(torch.cat([pos.flatten(), neg.flatten()])))])
        self.assertLess(projected_rows[0], len(feature))
        with torch.no_grad():
            prediction = optimized.predict(pos, targets, adj, feature, mask)
        torch.testing.assert_close(prediction, positive.detach()[torch.arange(2), targets], rtol=1e-10, atol=1e-12)
        keys = {"W.weight"} | {f"graph_sage.layers.{i}.{name}" for i in range(2)
                               for name in ("Aggregator.W.weight", "Aggregator.W.bias", "W.weight", "W.bias")}
        self.assertEqual(set(optimized.state_dict()), keys)

    def test_graph_config_rejects_noninteger_counts_and_invalid_seed(self) -> None:
        from src.graphsage import GraphSAGEConfig
        for kwargs in ({"hidden_dim": True}, {"epochs": 1.5}, {"seed": -1},
                       {"neighborhood_nums": (1.2, 2)}, {"max_sampling_iterations": 0},
                       {"lr": True}, {"lr": float("nan")}, {"deterministic": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GraphSAGEConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
