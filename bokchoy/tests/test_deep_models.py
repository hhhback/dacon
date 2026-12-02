"""Architecture and persistence checks; TensorFlow execution is optional."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.models.deep import build_model, compile_model, require_tensorflow, set_tf_seed


class DeepValidationTests(unittest.TestCase):
    """Invalid settings must fail before loading the optional backend."""

    def test_shape_checks_do_not_import_tensorflow(self) -> None:
        invalid = [
            ("missing", (1440, 29)),
            ("conv1d", (531, 29)),
            ("conv1d", (1440, 29, 5)),
            ("textcnn1d", (7, 29)),
            ("textcnn2d", (29, 29, 5)),
            ("textcnn2d", (1440, 29)),
            ("bilstm", (0, 29)),
            ("bilstm", (2.5, 29)),
            ("bilstm", (True, 29)),
        ]
        with patch("src.models.deep.require_tensorflow") as backend:
            for name, shape in invalid:
                with self.subTest(name=name, shape=shape), self.assertRaises(ValueError):
                    build_model(name, shape)
            backend.assert_not_called()

    def test_missing_backend_error_is_actionable(self) -> None:
        with patch("src.models.deep.importlib.import_module", side_effect=ModuleNotFoundError("tensorflow")):
            with self.assertRaisesRegex(ImportError, "requirements-deep.txt"):
                require_tensorflow()

    def test_schedule_and_seed_validation_precede_backend_import(self) -> None:
        with patch("src.models.deep.require_tensorflow") as backend:
            for learning_rate in (0, -0.1, float("nan"), float("inf"), True):
                with self.subTest(learning_rate=learning_rate), self.assertRaises(ValueError):
                    compile_model(None, learning_rate=learning_rate)
            for decay_steps in (0, -1, 2.5, True):
                with self.subTest(decay_steps=decay_steps), self.assertRaises(ValueError):
                    compile_model(None, decay_steps=decay_steps)
            for seed in (-1, 2**32, 1.5, True):
                with self.subTest(seed=seed), self.assertRaises(ValueError):
                    set_tf_seed(seed)
            with self.assertRaises(ValueError):
                set_tf_seed(1, deterministic="yes")
            backend.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is not installed")
class DeepExecutionTests(unittest.TestCase):
    """Exercise the real backend when installed, without network/model downloads."""

    def tearDown(self) -> None:
        require_tensorflow().keras.backend.clear_session()

    def test_original_architectures_and_forward_shapes(self) -> None:
        tensorflow = require_tensorflow()
        shapes = {
            "conv1d": (532, 3), "textcnn1d": (16, 3),
            "textcnn2d": (30, 3, 5), "bilstm": (8, 3),
        }
        for name, shape in shapes.items():
            with self.subTest(model=name):
                set_tf_seed(1011)
                model = build_model(name, shape)
                output = model(np.ones((2, *shape), dtype=np.float32), training=False).numpy()
                self.assertEqual(output.shape, (2, 1))
                self.assertTrue(np.isfinite(output).all())
                if name == "conv1d":
                    convolutions = [layer for layer in model.layers if isinstance(layer, tensorflow.keras.layers.Conv1D)]
                    self.assertEqual([layer.filters for layer in convolutions], [64, 128, 256, 512, 1024])
                    self.assertEqual([layer.kernel_size for layer in convolutions], [(7,), (6,), (5,), (4,), (3,)])
                    self.assertEqual([layer.strides for layer in convolutions], [(5,), (4,), (3,), (2,), (1,)])
                elif name == "textcnn2d":
                    convolutions = [layer for layer in model.layers if isinstance(layer, tensorflow.keras.layers.Conv2D)]
                    self.assertEqual([layer.kernel_size for layer in convolutions], [(10, 3), (20, 3), (30, 3)])
                    self.assertEqual(model.get_layer("concatenate").axis, 1)
                    self.assertEqual(model.get_layer("dropout").rate, 0.5)
                elif name == "bilstm":
                    recurrent = [layer for layer in model.layers if isinstance(layer, tensorflow.keras.layers.Bidirectional)]
                    self.assertEqual([layer.forward_layer.units for layer in recurrent], [128, 128])
                    self.assertEqual([layer.forward_layer.return_sequences for layer in recurrent], [True, False])
                    self.assertEqual(model.get_layer("dropout").rate, 0.1)
                tensorflow.keras.backend.clear_session()

    def test_training_and_weight_round_trip(self) -> None:
        set_tf_seed(1011)
        x = np.random.default_rng(1011).normal(size=(3, 16, 3)).astype(np.float32)
        y = np.array([[0.1], [0.2], [0.3]], dtype=np.float32)
        model = build_model("textcnn1d", (16, 3))
        compile_model(model)
        scores = model.train_on_batch(x, y)
        self.assertTrue(np.isfinite(np.asarray(scores)).all())
        before = model(x, training=False).numpy()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "round_trip.weights.h5"
            model.save_weights(path)
            restored = build_model("textcnn1d", (16, 3))
            restored.load_weights(path)
            np.testing.assert_allclose(restored(x, training=False).numpy(), before, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
