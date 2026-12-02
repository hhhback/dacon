"""TensorFlow model definitions extracted from the supplied Bokchoy notebooks.

TensorFlow is imported only when a deep-learning operation is requested.  The
``textcnn2d`` network convolves a sensor-time matrix, not photographs.  Duplicate
functions called ``build_bilstm_model`` in the older notebooks actually contain
the ``textcnn1d`` architecture; ``bilstm`` below is the real two-layer recurrent
network from ``DL_approach_y_log.ipynb``.
"""

from __future__ import annotations

import importlib
import math
from numbers import Integral, Real
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import tensorflow as tf


MODEL_NAMES = ("conv1d", "textcnn1d", "textcnn2d", "bilstm")
_CONV_BLOCKS = ((64, 7, 5), (128, 6, 4), (256, 5, 3), (512, 4, 2), (1024, 3, 1))


def require_tensorflow() -> ModuleType:
    """Import the optional TensorFlow backend when it is actually needed.

    Returns:
        The imported TensorFlow module.

    Raises:
        ImportError: TensorFlow is missing or its native runtime cannot load.
    """
    try:
        return importlib.import_module("tensorflow")
    except (ImportError, OSError) as exc:
        raise ImportError(
            "Deep-learning experiments require a working TensorFlow installation. "
            "From the bokchoy directory run: python -m pip install -r "
            "requirements-deep.txt . Check that TensorFlow supports your Python "
            "version and platform. The tabular experiments do not need TensorFlow."
        ) from exc


def _validate_input_shape(name: str, input_shape: tuple[int, ...]) -> tuple[int, ...]:
    """Validate dimensions without importing TensorFlow."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {name!r}; choose one of {MODEL_NAMES}.")
    expected_rank = 3 if name == "textcnn2d" else 2
    if not isinstance(input_shape, (tuple, list)) or len(input_shape) != expected_rank:
        description = "(time, features, window_width)" if expected_rank == 3 else "(time, features)"
        raise ValueError(f"{name} expects input_shape={description}, excluding batch size.")
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value <= 0 for value in input_shape):
        raise ValueError("Every input dimension must be a positive integer.")
    shape = tuple(int(value) for value in input_shape)
    time_steps = shape[0]
    if name == "conv1d":
        remaining = time_steps
        for _, kernel_size, strides in _CONV_BLOCKS:
            remaining = (remaining - kernel_size) // strides + 1
            if remaining < 1:
                raise ValueError("conv1d needs at least 532 time steps for its original valid convolutions.")
    elif name == "textcnn1d" and time_steps < 8:
        raise ValueError("textcnn1d needs at least 8 time steps for its three pooling layers.")
    elif name == "textcnn2d" and time_steps < 30:
        raise ValueError("textcnn2d needs at least 30 time steps for its largest temporal kernel.")
    return shape


def build_model(name: str, input_shape: tuple[int, ...]) -> tf.keras.Model:
    """Build one original sensor-regression architecture with a scalar output.

    Args:
        name: One of ``conv1d``, ``textcnn1d``, ``textcnn2d`` or ``bilstm``.
        input_shape: Sample shape without batch size. Most models use
            ``(time, features)``; the 2D TextCNN uses
            ``(time, features, window_width)``.

    Returns:
        An uncompiled Keras model producing one growth-rate value per sample.

    Raises:
        ValueError: The model name or input shape is invalid.
        ImportError: TensorFlow cannot be loaded.
    """
    shape = _validate_input_shape(name, input_shape)
    tensorflow = require_tensorflow()
    layers = tensorflow.keras.layers
    inputs = layers.Input(shape=shape, name="sensors")

    if name == "conv1d":
        x = inputs
        for block, (filters, kernel_size, strides) in enumerate(_CONV_BLOCKS, start=1):
            x = layers.Conv1D(
                filters, kernel_size, strides=strides, padding="valid",
                data_format="channels_last", name=f"conv_{block}",
            )(x)
            x = layers.BatchNormalization(name=f"batch_norm_{block}")(x)
            x = layers.Activation("relu", name=f"relu_{block}")(x)
        x = layers.GlobalAveragePooling1D(data_format="channels_last", name="global_average")(x)
    elif name == "textcnn1d":
        x = inputs
        for block, filters in enumerate((128, 64, 32), start=1):
            x = layers.Conv1D(
                filters=filters, kernel_size=4, padding="same", activation="relu",
                data_format="channels_last", name=f"conv_{block}",
            )(x)
            x = layers.MaxPooling1D(
                pool_size=2, data_format="channels_last", name=f"max_pool_{block}",
            )(x)
        x = layers.Flatten(name="flatten")(x)
        x = layers.Dense(256, activation="relu", name="hidden")(x)
    elif name == "textcnn2d":
        time_steps, feature_count, _ = shape
        branches = []
        for kernel_size in (10, 20, 30):
            branch = layers.Conv2D(
                filters=128, kernel_size=(kernel_size, feature_count),
                padding="valid", activation="relu", data_format="channels_last",
                name=f"conv_{kernel_size}",
            )(inputs)
            branch = layers.MaxPool2D(
                pool_size=(time_steps - kernel_size + 1, 1), strides=(1, 1),
                padding="valid", data_format="channels_last", name=f"max_pool_{kernel_size}",
            )(branch)
            branches.append(branch)
        x = layers.Concatenate(axis=1, name="concatenate")(branches)
        x = layers.Flatten(name="flatten")(x)
        x = layers.Dropout(0.5, name="dropout")(x)
    else:
        x = layers.Bidirectional(
            layers.LSTM(128, return_sequences=True), name="bilstm_1",
        )(inputs)
        x = layers.Bidirectional(layers.LSTM(128), name="bilstm_2")(x)
        x = layers.Dropout(0.1, name="dropout")(x)

    outputs = layers.Dense(1, name="rate")(x)
    return tensorflow.keras.Model(inputs=inputs, outputs=outputs, name=name)


def compile_model(
    model: tf.keras.Model,
    learning_rate: float = 0.0003,
    decay_steps: int = 1000,
) -> None:
    """Compile using the original Adam, cosine decay, MSE and RMSE settings.

    Args:
        model: A Keras regression model to compile in place.
        learning_rate: Positive initial learning rate.
        decay_steps: Positive number of optimizer steps in the cosine schedule.

    Raises:
        ValueError: A schedule parameter is invalid.
        ImportError: TensorFlow cannot be loaded.
    """
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, Real)
        or not math.isfinite(float(learning_rate))
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be finite and positive.")
    if isinstance(decay_steps, bool) or not isinstance(decay_steps, Integral) or decay_steps <= 0:
        raise ValueError("decay_steps must be a positive integer.")
    tensorflow = require_tensorflow()
    schedule = tensorflow.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=float(learning_rate), decay_steps=int(decay_steps),
    )
    model.compile(
        optimizer=tensorflow.keras.optimizers.Adam(learning_rate=schedule),
        loss=tensorflow.keras.losses.MeanSquaredError(),
        metrics=[tensorflow.keras.metrics.RootMeanSquaredError()],
    )


def set_tf_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and TensorFlow; optionally request deterministic ops.

    This does not retroactively change the interpreter's hash seed. Set
    ``PYTHONHASHSEED`` before starting Python when hash reproducibility is needed.
    Exact numerical equivalence across TensorFlow versions and devices is not
    guaranteed.

    Args:
        seed: Integer in NumPy's unsigned 32-bit seed range.
        deterministic: Whether to enable TensorFlow operation determinism.

    Raises:
        ValueError: The seed or deterministic flag is invalid.
        ImportError: TensorFlow cannot be loaded.
    """
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    if not isinstance(deterministic, bool):
        raise ValueError("deterministic must be a boolean.")
    tensorflow = require_tensorflow()
    tensorflow.keras.utils.set_random_seed(int(seed))
    if deterministic:
        tensorflow.config.experimental.enable_op_determinism()
