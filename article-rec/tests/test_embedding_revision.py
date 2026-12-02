"""Regression checks for streaming walks, checkpoint failure, and text extraction."""
from __future__ import annotations

import importlib.util
import itertools
import random
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO

import numpy as np
import pandas as pd

from src.deepwalk import BestEpochCallback, DeepWalkConfig, WalkCorpus, fit_deepwalk, grouped_adjacency, random_walk
from src.text_embedding import TextConfig, build_text_features, fit_text, get_embeddings


class WalkCorpusTests(unittest.TestCase):
    def setUp(self) -> None:
        self.a = {"A": ["u", "u"], "B": ["u", "v"], "C": ["v"]}
        self.b = {"u": ["A", "A", "B"], "v": ["B", "C"]}

    def test_stream_matches_original_loop_and_repeats_independently(self) -> None:
        random.seed(22)
        expected = random_walk(3, 8, list(self.a), self.a, self.b)
        state = random.getstate()
        corpus = WalkCorpus(3, 8, list(self.a), self.a, self.b, seed=22)
        first, second = iter(corpus), iter(corpus)
        self.assertEqual(next(first), next(second))
        self.assertEqual(list(corpus), expected)
        self.assertEqual(list(corpus), expected)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(len(corpus), 9)
        self.a["A"].clear()
        self.assertEqual(list(corpus), expected)

    def test_million_walks_do_not_allocate_a_million_walk_lists(self) -> None:
        tracemalloc.start()
        try:
            corpus = WalkCorpus(1_000_000, 50, list(self.a), self.a, self.b)
            prefix = list(itertools.islice(corpus, 3))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(len(corpus), 3_000_000)
        self.assertEqual([len(walk) for walk in prefix], [50, 50, 50])
        self.assertLess(peak, 1_000_000)

    def test_invalid_counts_seeds_and_direct_ids_fail_before_training(self) -> None:
        for value in (True, 1.5, 0, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                DeepWalkConfig(num_walks=value)
        for seed in (True, -1, 2**32, 1.5):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                DeepWalkConfig(seed=seed)
        for item in (None, np.nan, " ", True, ["A"]):
            with self.subTest(item=item), self.assertRaises(ValueError):
                grouped_adjacency(pd.DataFrame({"articleID": [item], "userID": ["u"]}), "articleID", "userID")
        history = pd.DataFrame({"articleID": ["A"], "userID": ["u"]})
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(FileNotFoundError):
            fit_deepwalk(history, Path(directory), DeepWalkConfig(pretrained_model=Path(directory) / "absent.model"))


class CheckpointTests(unittest.TestCase):
    """File-writing doubles exercise save failures, not model training."""

    def test_failed_save_retains_previous_bytes_and_restores_training_state(self) -> None:
        class FailingSave:
            callbacks = ["callback"]
            corpus_iterable = ["corpus"]

            def get_latest_training_loss(self) -> float:
                return 5.0

            def save(self, handle: BinaryIO, **kwargs: object) -> None:
                assert self.callbacks is None and self.corpus_iterable is None
                assert kwargs == {}
                handle.write(b"partial")
                raise OSError("simulated disk failure")

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "best.model"
            target.write_bytes(b"previous")
            model, callback = FailingSave(), BestEpochCallback(target)
            with self.assertRaisesRegex(OSError, "simulated"):
                callback.on_epoch_end(model)
            self.assertEqual(target.read_bytes(), b"previous")
            self.assertEqual(list(Path(directory).iterdir()), [target])
            self.assertEqual(model.callbacks, ["callback"])
            self.assertEqual(model.corpus_iterable, ["corpus"])
            self.assertIsNone(callback.best_epoch)
            self.assertEqual(callback.epoch_losses, [])

    def test_nonfinite_and_decreasing_cumulative_losses_are_rejected(self) -> None:
        for current, previous in ((np.nan, 0.0), (np.inf, 0.0), (2.0, 3.0)):
            with self.subTest(current=current):
                callback = BestEpochCallback(Path("never-written.model"))
                callback.previous_cumulative_loss = previous
                model = SimpleNamespace(get_latest_training_loss=lambda: current)
                with self.assertRaises(FloatingPointError):
                    callback.on_epoch_end(model)


class TextValidationTests(unittest.TestCase):
    def test_tuple_join_matches_notebook_including_literal_na_and_spacing(self) -> None:
        frame = pd.DataFrame({"articleID": ["NA", "NULL", "001"],
                              "userID": ["writer", "author", "owner"],
                              "title": [None, " Title ", pd.NA], "body": ["Body", np.nan, " NA "]})
        expected = frame[frame.columns[1:]].apply(lambda row: " ".join(row.fillna("")).strip(), axis=1).tolist()
        self.assertEqual(build_text_features(frame), expected)
        self.assertEqual(build_text_features(frame, ["body", "title"]), ["Body", "Title", "NA"])

    def test_invalid_direct_ids_and_duplicate_columns_fail_before_encoder_import(self) -> None:
        for ids in (["A", "A"], ["A", None], ["A", " "], [1, "1"]):
            frame = pd.DataFrame({"articleID": ids, "title": ["x", "y"]})
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                fit_text(frame, Path("never-created"), TextConfig())
        duplicate = pd.DataFrame([["A", "x", "y"]], columns=["articleID", "title", "title"])
        with self.assertRaisesRegex(ValueError, "unique"):
            build_text_features(duplicate)
        frame = pd.DataFrame({"articleID": ["A"], "title": ["x"]})
        with self.assertRaises(ValueError):
            build_text_features(frame, ["title", "title"])

    def test_text_settings_require_integral_counts_and_explicit_valid_revision(self) -> None:
        for value in (True, 1.5, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TextConfig(num_workers=value)
        self.assertEqual(TextConfig(num_workers=0).num_workers, 0)
        self.assertEqual(TextConfig(revision="commit-sha").revision, "commit-sha")
        with self.assertRaises(ValueError):
            TextConfig(revision=" ")
        with self.assertRaisesRegex(ValueError, "total_rows"):
            get_embeddings(iter([]), None, None, "cpu")


@unittest.skipUnless(importlib.util.find_spec("gensim") is not None,
                     "Gensim unavailable; genuine pretrained-vocabulary test was not executed.")
class LoadedVocabularyTests(unittest.TestCase):
    def test_pretrained_model_requires_every_history_article(self) -> None:
        from gensim.models import Word2Vec

        model = Word2Vec(sentences=[["A", "B"]] * 5, vector_size=4, min_count=1, workers=1, epochs=1)
        history = pd.DataFrame({"userID": ["u", "u"], "articleID": ["A", "C"]})
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "existing.model"
            model.save(str(source), separately=[])
            with self.assertRaisesRegex(ValueError, "missing history article"):
                fit_deepwalk(history, Path(directory) / "output", DeepWalkConfig(pretrained_model=source))


@unittest.skipUnless(importlib.util.find_spec("torch") is not None,
                     "PyTorch unavailable; genuine tensor pooling tests were not executed.")
class TextTensorTests(unittest.TestCase):
    """Use real torch arithmetic and a tiny deterministic encoder; no downloads."""

    def make_encoder(self):
        import torch

        class Encoder(torch.nn.Module):
            def forward(self, input_ids, attention_mask):
                self.inference_enabled = torch.is_inference_mode_enabled()
                self.grad_enabled = torch.is_grad_enabled()
                values = input_ids.float()
                return SimpleNamespace(last_hidden_state=torch.stack((values, 2 * values), dim=-1))

        def tokenizer(batch, **options):
            values = {"short": [2.0], "long": [4.0, 8.0, 12.0], "last": [10.0, 14.0]}
            width = max(len(values[text]) for text in batch)
            rows = [values[text] + [100.0] * (width - len(values[text])) for text in batch]
            mask = [[1] * len(values[text]) + [0] * (width - len(values[text])) for text in batch]
            return {"input_ids": torch.tensor(rows), "attention_mask": torch.tensor(mask)}

        return Encoder(), tokenizer

    def test_unmasked_pooling_preserves_pad_values_and_last_batch_order(self) -> None:
        model, tokenizer = self.make_encoder()
        vectors = get_embeddings([["short", "long"], ["last"]], model, tokenizer, "cpu", total_rows=3)
        np.testing.assert_allclose(vectors, [[202 / 3, 404 / 3], [8, 16], [12, 24]], rtol=1e-6)
        self.assertEqual(vectors.dtype, np.float32)
        self.assertTrue(model.inference_enabled)
        self.assertFalse(model.grad_enabled)
        self.assertFalse(model.training)

    def test_partial_or_overproducing_loaders_never_return_uninitialized_rows(self) -> None:
        for count in (1, 3):
            with self.subTest(total_rows=count), self.assertRaises(ValueError):
                model, tokenizer = self.make_encoder()
                get_embeddings([["short", "long"]], model, tokenizer, "cpu", total_rows=count)


if __name__ == "__main__":
    unittest.main()
