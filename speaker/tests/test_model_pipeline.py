"""Offline model regressions; skipped explicitly when PyTorch is not installed.

These tests use a tiny injected backbone and tokenizer spy. They never load
transformers, contact Hugging Face, or download model weights.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_TORCH:
    import numpy as np
    import torch
    from torch import nn

    from src.datasets import SpeakerDataset
    from src.checkpoint import restore_state, save_model_state
    from src.engine import fit, predict, validate
    from src.model import BertPoolingCLS
    from src.utils import seed_everything

    class TinyBackbone(nn.Module):
        """Return known hidden states regardless of the attention mask."""

        def __init__(self, hidden_size: int = 5) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=hidden_size)
            self.register_buffer(
                "hidden",
                torch.stack(
                    [
                        torch.arange(1, hidden_size + 1, dtype=torch.float32),
                        torch.arange(11, hidden_size + 11, dtype=torch.float32),
                    ]
                ).unsqueeze(0),
            )

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            return (self.hidden.expand(input_ids.shape[0], -1, -1),)

    class TokenizerSpy:
        """Record encode_plus arguments and return a fixed-length tensor batch."""

        def __init__(self) -> None:
            self.calls = []

        def encode_plus(self, sentence, **kwargs):
            self.calls.append((sentence, kwargs.copy()))
            shape = (1, kwargs["max_length"])
            return {
                "input_ids": torch.ones(shape, dtype=torch.long),
                "attention_mask": torch.ones(shape, dtype=torch.long),
                "token_type_ids": torch.zeros(shape, dtype=torch.long),
            }

    class ConstantClassifier(nn.Module):
        """Provide differentiable, deliberately wrong logits for engine tests."""

        def __init__(self) -> None:
            super().__init__()
            self.num_labels = 2
            self.model_output = "classifier"
            self.logits = nn.Parameter(torch.tensor([2.0, 0.0]))

        def forward(self, inputs):
            return self.logits.unsqueeze(0).expand(inputs["input_ids"].shape[0], -1)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed; offline model tests require torch.")
class ModelPipelineTests(unittest.TestCase):
    """Protect model semantics and the explicit notebook defect repairs."""

    @staticmethod
    def inputs(rows: int = 1, length: int = 2):
        """Create a padded batch with only its first token marked valid."""
        attention = torch.zeros((rows, length), dtype=torch.long)
        attention[:, 0] = 1
        return {
            "input_ids": torch.ones((rows, length), dtype=torch.long),
            "attention_mask": attention,
            "token_type_ids": torch.zeros((rows, length), dtype=torch.long),
        }

    def test_dynamic_classifier_uses_padding_inclusive_mean(self) -> None:
        model = BertPoolingCLS(num_labels=2, backbone=TinyBackbone(hidden_size=5))
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.zero_()
            model.classifier.weight[0, 0] = 1.0
            model.classifier.weight[1, 4] = 1.0

        output = model(self.inputs())

        self.assertEqual(model.classifier.in_features, 5)
        self.assertEqual(tuple(output.shape), (1, 2))
        # The padded second token participates: the mean is [6, 7, 8, 9, 10].
        # CLS-only or mask-weighted pooling would instead yield [1, ..., 5].
        torch.testing.assert_close(output, torch.tensor([[6.0, 10.0]]))

    def test_notebook_pooling_returns_the_embedding(self) -> None:
        model = BertPoolingCLS(
            num_labels=2, backbone=TinyBackbone(hidden_size=5),
            model_output="notebook-pooling",
        )

        output = model(self.inputs())

        self.assertEqual(tuple(output.shape), (1, 5))
        torch.testing.assert_close(output, torch.tensor([[6.0, 7.0, 8.0, 9.0, 10.0]]))

    def test_tokenizer_options_and_length_one_shape(self) -> None:
        tokenizer = TokenizerSpy()
        dataset = SpeakerDataset(["hello </s> speaker </s> 7"], tokenizer, max_length=1, labels=[1])

        encoded, label = dataset[0]

        self.assertEqual(
            tokenizer.calls,
            [
                (
                    "hello </s> speaker </s> 7",
                    {
                        "add_special_tokens": True,
                        "padding": "max_length",
                        "max_length": 1,
                        "truncation": True,
                        "return_tensors": "pt",
                        "return_token_type_ids": True,
                        "return_attention_mask": True,
                    },
                )
            ],
        )
        self.assertTrue(all(tuple(value.shape) == (1,) for value in encoded.values()))
        self.assertEqual(label.dtype, torch.long)
        self.assertEqual(label.item(), 1)

    def test_notebook_predictions_outside_label_mapping_are_rejected(self) -> None:
        model = BertPoolingCLS(
            num_labels=2, backbone=TinyBackbone(hidden_size=5),
            model_output="notebook-pooling",
        )
        # The largest embedding coordinate has index 4, but only labels 0/1 exist.
        with self.assertRaisesRegex(ValueError, "outside the saved label mapping"):
            predict(model, [self.inputs()], device="cpu", num_labels=2)

    def test_zero_f1_first_epoch_is_saved_and_equal_score_does_not_replace_it(self) -> None:
        model = ConstantClassifier()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)
        batch = (self.inputs(length=1), torch.tensor([1], dtype=torch.long))
        saved_epochs = []

        def save_best(selected_model, epoch, score):
            self.assertIs(selected_model, model)
            self.assertEqual(score, 0.0)
            saved_epochs.append(epoch)

        with contextlib.redirect_stdout(io.StringIO()):
            history, best_epoch, best_score = fit(
                model, optimizer, [batch], [batch], device="cpu", epochs=2,
                on_improvement=save_best,
            )

        self.assertEqual([row["val_micro_f1"] for row in history], [0.0, 0.0])
        self.assertEqual((best_epoch, best_score), (1, 0.0))
        self.assertEqual(saved_epochs, [1])

    def test_validation_retains_mean_of_batch_losses_and_micro_f1(self) -> None:
        model = ConstantClassifier()
        batches = [
            (self.inputs(rows=2), torch.tensor([0, 0], dtype=torch.long)),
            (self.inputs(rows=1), torch.tensor([1], dtype=torch.long)),
        ]

        loss, score = validate(model, batches, device="cpu")

        expected_loss = (math.log1p(math.exp(-2.0)) + math.log1p(math.exp(2.0))) / 2
        self.assertAlmostEqual(loss, expected_loss, places=6)
        self.assertAlmostEqual(score, 2 / 3)

    def test_dataset_rejects_silent_label_coercion_and_empty_input(self) -> None:
        tokenizer = TokenizerSpy()
        for labels in ([True], [np.bool_(True)], [1.0], [0.9], [-1], [2**63]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                SpeakerDataset(["text"], tokenizer, 2, labels=labels)
        self.assertEqual(SpeakerDataset(["text"], tokenizer, 2, labels=[np.int64(1)]).labels.item(), 1)
        for sentences in ([], "one string"):
            with self.subTest(sentences=sentences), self.assertRaises(ValueError):
                SpeakerDataset(sentences, tokenizer, 2)

    def test_malformed_tokenizer_outputs_fail_before_batching(self) -> None:
        class BrokenTokenizer(TokenizerSpy):
            def __init__(self, variant):
                super().__init__()
                self.variant = variant

            def encode_plus(self, sentence, **kwargs):
                encoded = super().encode_plus(sentence, **kwargs)
                if self.variant == "missing_mask":
                    encoded.pop("attention_mask")
                elif self.variant == "wrong_shape":
                    encoded["input_ids"] = encoded["input_ids"].squeeze(0)
                elif self.variant == "float_ids":
                    encoded["input_ids"] = encoded["input_ids"].float()
                elif self.variant == "negative_ids":
                    encoded["input_ids"][0, 0] = -1
                elif self.variant == "empty_mask":
                    encoded["attention_mask"].zero_()
                return encoded

        for variant in ("missing_mask", "wrong_shape", "float_ids", "negative_ids", "empty_mask"):
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                SpeakerDataset(["text"], BrokenTokenizer(variant), 2)[0]

    def test_backbone_metadata_and_hidden_shapes_are_checked(self) -> None:
        invalid_backbone = TinyBackbone()
        invalid_backbone.config.hidden_size = True
        with self.assertRaises(ValueError):
            BertPoolingCLS(num_labels=2, backbone=invalid_backbone)
        model = BertPoolingCLS(num_labels=2, backbone=TinyBackbone())
        with self.assertRaisesRegex(ValueError, "hidden state must have shape"):
            # The fake backbone always returns two tokens; this input has one.
            model(self.inputs(length=1))
        bad_inputs = self.inputs()
        bad_inputs["attention_mask"] = torch.ones((1, 3), dtype=torch.long)
        with self.assertRaises(ValueError):
            model(bad_inputs)

    def test_empty_loaders_are_errors_for_every_engine_entrypoint(self) -> None:
        model = ConstantClassifier()
        batch = (self.inputs(), torch.tensor([1], dtype=torch.long))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)
        for name, call in (
            ("validate", lambda: validate(model, [], "cpu")),
            ("predict", lambda: predict(model, [], "cpu", 2)),
            ("fit", lambda: fit(model, optimizer, [], [batch], "cpu", 1)),
        ):
            with self.subTest(entrypoint=name), self.assertRaisesRegex(ValueError, "empty"):
                call()

    def test_inference_rejects_nonfinite_logits_wrong_batch_and_class_mapping(self) -> None:
        model = ConstantClassifier()
        with torch.no_grad():
            model.logits[0] = float("nan")
        with self.assertRaisesRegex(ValueError, "NaN"):
            predict(model, [self.inputs()], "cpu", 2)

        class WrongBatchClassifier(ConstantClassifier):
            def forward(self, inputs):
                return self.logits.unsqueeze(0).expand(inputs["input_ids"].shape[0] + 1, -1)

        with self.assertRaisesRegex(ValueError, "row count"):
            predict(WrongBatchClassifier(), [self.inputs()], "cpu", 2)
        with self.assertRaisesRegex(ValueError, "class count"):
            predict(ConstantClassifier(), [self.inputs()], "cpu", 3)

    def test_loss_checks_declared_labels_even_in_notebook_pooling_mode(self) -> None:
        model = BertPoolingCLS(num_labels=2, backbone=TinyBackbone(), model_output="notebook-pooling")
        for labels in (torch.tensor([3]), torch.tensor([-1]), torch.tensor([1.0]), torch.tensor([True])):
            with self.subTest(dtype=str(labels.dtype), values=labels.tolist()), self.assertRaises(ValueError):
                validate(model, [(self.inputs(), labels)], "cpu")

    def test_seed_repeats_rng_draws_and_records_effective_determinism(self) -> None:
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        cudnn_deterministic = torch.backends.cudnn.deterministic
        cudnn_benchmark = torch.backends.cudnn.benchmark
        try:
            with patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}):
                first_config = seed_everything(1011)
                first = (random.random(), np.random.random(), torch.rand(3))
                second_config = seed_everything(1011)
                second = (random.random(), np.random.random(), torch.rand(3))
                self.assertEqual(first[:2], second[:2])
                torch.testing.assert_close(first[2], second[2])
                self.assertEqual(first_config, second_config)
                self.assertTrue(first_config["deterministic_algorithms"])
                self.assertEqual(first_config["cublas_workspace_config"], ":4096:8")
                self.assertFalse(seed_everything(1011, deterministic=False)["deterministic_algorithms"])
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
            torch.backends.cudnn.deterministic = cudnn_deterministic
            torch.backends.cudnn.benchmark = cudnn_benchmark

    def test_tensor_state_round_trip_and_unreadable_weights_error(self) -> None:
        model = ConstantClassifier()
        expected = model.logits.detach().clone()
        with tempfile.TemporaryDirectory() as temporary:
            save_model_state(model, temporary)
            with torch.no_grad():
                model.logits.fill_(100.0)
            restore_state(model, temporary)
            torch.testing.assert_close(model.logits.detach(), expected)
            (Path(temporary) / "model_state.pt").write_bytes(b"invalid weight serialization")
            with self.assertRaises(ValueError):
                restore_state(model, temporary)


if __name__ == "__main__":
    unittest.main()
