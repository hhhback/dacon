"""Small, genuine-library integration tests; missing backends are explicit skips.

Run with ``python -m unittest discover -s tests -v`` from article-rec. These
tests never replace PyTorch or Gensim with mocks and never download models.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts import EmbeddingTable


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None,
    "PyTorch is not installed; real tensor/optimizer tests were not executed.",
)
class CustomGraphSAGEIntegrationTests(unittest.TestCase):
    """Exercise padding, zero-degree graphs and checkpointed training."""

    @classmethod
    def setUpClass(cls) -> None:
        import torch
        from src.graphsage import GraphSAGEConfig, MyModel, fit_graphsage, make_collate_fn

        cls.torch = torch
        cls.config_type = GraphSAGEConfig
        cls.model_type = MyModel
        cls.fit = staticmethod(fit_graphsage)
        cls.collate = staticmethod(make_collate_fn)

    def test_predictions_are_invariant_to_other_samples_padding(self) -> None:
        torch = self.torch
        torch.manual_seed(22)
        model = self.model_type(input_dim=4, hidden_dim=8, K=2).eval()
        feature = torch.arange(24, dtype=torch.float32).reshape(6, 4) / 10
        small = {
            "train": False, "nodes": [2, 3], "target_node": 0,
            "adj": np.array([[0, 1], [1, 0]], dtype=np.float32),
        }
        large = {
            "train": False, "nodes": [0, 1, 4], "target_node": 0,
            "adj": np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=np.float32),
        }
        alone, mixed = self.collate([small]), self.collate([small, large])
        with torch.no_grad():
            expected = model.predict(feature=feature, **alone)[0]
            actual = model.predict(feature=feature, **mixed)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertEqual(mixed["valid_mask"].tolist(), [[True, True, False], [True] * 3])

    def test_sparse_and_zero_features_have_finite_forward_backward(self) -> None:
        torch = self.torch
        samples = [
            {"train": True, "nodes": [2], "target_node": 0,
             "adj": np.zeros((1, 1), dtype=np.float32), "neg_nodes": [2]},
            {"train": True, "nodes": [0, 1], "target_node": 0,
             "adj": np.array([[0, 1], [1, 0]], dtype=np.float32), "neg_nodes": [0, 3]},
        ]
        batch = self.collate(samples)
        for zero_weights in (False, True):
            with self.subTest(zero_weights=zero_weights):
                torch.manual_seed(22)
                model = self.model_type(input_dim=4, hidden_dim=8, K=2)
                if zero_weights:
                    with torch.no_grad():
                        for parameter in model.parameters():
                            parameter.zero_()
                loss = model(feature=torch.zeros((4, 4)), **batch)
                self.assertTrue(bool(torch.isfinite(loss)))
                loss.backward()
                gradients = [parameter.grad for parameter in model.parameters()]
                self.assertTrue(all(grad is not None for grad in gradients))
                self.assertTrue(all(bool(torch.isfinite(grad).all()) for grad in gradients))

    def test_tiny_fit_exports_finite_id_aligned_best_checkpoint(self) -> None:
        history = pd.DataFrame({
            "userID": ["U0", "U0", "U0", "U1", "U1", "U2"],
            "articleID": ["A2", "A0", "A1", "A4", "A3", "A5"],
        })
        features = EmbeddingTable(
            article_ids=["A5", "A4", "A3", "A2", "A1", "A0"],
            vectors=np.arange(24, dtype=np.float32).reshape(6, 4) / 10,
            method="text",
        )
        config = self.config_type(
            hidden_dim=8, neighborhood_nums=(2, 2), epochs=2,
            batch_size=2, num_workers=0, device="cpu",
        )
        with tempfile.TemporaryDirectory() as directory:
            result = self.fit(history, features, Path(directory), config)
            checkpoint_path = Path(directory) / "graphsage.pt"
            self.assertTrue(checkpoint_path.is_file())
            checkpoint = self.torch.load(checkpoint_path, weights_only=True, map_location="cpu")
        self.assertEqual(result.article_ids, history["articleID"].unique().tolist())
        self.assertEqual(result.vectors.shape, (6, 8))
        self.assertTrue(np.isfinite(result.vectors).all())
        self.assertEqual(result.method, "graphsage")
        self.assertEqual(checkpoint["article_ids"], result.article_ids)
        self.assertIn(checkpoint["best_epoch"], (1, 2))
        self.assertEqual(len(result.metadata["train_losses"]), 2)
        self.assertTrue(np.isfinite(result.metadata["train_losses"]).all())


@unittest.skipUnless(
    importlib.util.find_spec("gensim") is not None,
    "Gensim is not installed; real CBOW training/checkpoint test was not executed.",
)
class DeepWalkIntegrationTests(unittest.TestCase):
    """Verify the real CBOW constructor, callback, reload and ID-vector export."""

    def test_tiny_cbow_fit_and_best_checkpoint_export(self) -> None:
        from gensim.models import Word2Vec
        from src.deepwalk import DeepWalkConfig, fit_deepwalk

        history = pd.DataFrame({
            "userID": ["U0", "U0", "U0", "U1", "U1", "U2"],
            "articleID": ["A2", "A0", "A1", "A1", "A3", "A3"],
        })
        config = DeepWalkConfig(
            num_walks=4, walk_length=8, embedding_size=8, epochs=2, workers=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            result = fit_deepwalk(history, Path(directory), config)
            checkpoint_path = Path(directory) / "deepwalk.model"
            self.assertTrue(checkpoint_path.is_file())
            checkpoint = Word2Vec.load(str(checkpoint_path))
        self.assertEqual(result.article_ids, ["A0", "A1", "A2", "A3"])
        self.assertEqual(result.vectors.shape, (4, 8))
        self.assertTrue(np.isfinite(result.vectors).all())
        self.assertEqual(checkpoint.sg, 0)
        self.assertEqual(checkpoint.window, 8)
        expected = np.stack([checkpoint.wv[item] for item in result.article_ids])
        np.testing.assert_array_equal(result.vectors, expected)
        self.assertTrue(result.metadata["trained_in_this_run"])
        self.assertEqual(len(result.metadata["epoch_training_losses"]), 2)


if __name__ == "__main__":
    unittest.main()
