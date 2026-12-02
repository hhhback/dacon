"""Past-only window indexing with batch-sized materialization."""

from __future__ import annotations

from typing import Any, Iterator, Sequence
import math

import numpy as np
import pandas as pd


class CausalWindowPlan:
    """Record window indices without allocating a days × width sensor tensor.

    A sample uses its own observation day and the preceding width-1 calendar
    days from the same case. At the beginning of a case, repeat the earliest
    available day. This fixed boundary rule uses no future observations.
    """

    def __init__(self, samples: Sequence[Any], width: int = 1) -> None:
        if not samples or type(width) is not int or width < 1:
            raise ValueError("Need nonempty samples and a positive integer width")
        self.width = width
        self.history_indices = np.empty((len(samples), width), dtype=np.int64)
        self.source_start = np.empty(len(samples), dtype="datetime64[ns]")
        self.source_end = np.empty(len(samples), dtype="datetime64[ns]")
        groups: dict[str, list[int]] = {}
        for index, sample in enumerate(samples):
            groups.setdefault(sample.case_id, []).append(index)
        for case_id, positions in groups.items():
            positions.sort(key=lambda i: samples[i].source_start)
            dates = [pd.Timestamp(samples[i].source_start).normalize() for i in positions]
            if any((later - earlier) != pd.Timedelta(days=1) for earlier, later in zip(dates, dates[1:])):
                raise ValueError(f"{case_id}: causal windows require consecutive daily observations")
            for offset, position in enumerate(positions):
                past = [positions[max(0, offset - width + 1 + j)] for j in range(width)]
                self.history_indices[position] = past
                self.source_start[position] = pd.Timestamp(samples[past[0]].source_start).to_datetime64()
                self.source_end[position] = pd.Timestamp(samples[position].source_end).to_datetime64()
                if pd.Timestamp(samples[position].source_end) >= pd.Timestamp(samples[position].target_time):
                    raise ValueError("Observed sensors must end before the forecast target time")

    def batch(self, values: np.ndarray, rows: np.ndarray, *, layout: str = "notebook", output_2d: bool = False) -> np.ndarray:
        """Materialize only the requested samples, preserving source layout math.

        Args:
            values: One daily tensor per plan row, shaped (days, minutes, sensors).
            rows: Integer positions to materialize.
            layout: notebook uses day/time concatenation followed by reshape;
                channels groups the same sensor and minute across past days.
            output_2d: Return (batch, minutes, sensors, width) for sensor Conv2D.
        """
        rows = np.asarray(rows)
        if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer) or rows.size == 0:
            raise ValueError("Window rows must be a nonempty integer vector")
        if (rows < 0).any() or (rows >= len(self.history_indices)).any():
            raise ValueError("Window row index out of range")
        if values.ndim != 3 or len(values) != len(self.history_indices):
            raise ValueError("Window values do not match the indexed daily samples")
        if layout not in {"notebook", "channels"} or type(output_2d) is not bool:
            raise ValueError("Invalid window layout or output rank")
        batch = values[self.history_indices[rows]]
        if not np.isfinite(batch).all():
            raise ValueError("Window contains nonfinite sensor values")
        count, _, steps, features = batch.shape
        if layout == "channels":
            batch = batch.transpose(0, 2, 3, 1)
        if output_2d:
            return np.ascontiguousarray(batch.reshape(count, steps, features, self.width))
        return np.ascontiguousarray(batch.reshape(count, steps, features * self.width))


def enforce_tensor_budget(shape: Sequence[int], config: Any, *, dtype_bytes: int = 4, batch_size: int | None = None) -> int:
    """Reject an estimated daily-tensor plus two prefetched batches over budget.

    This is a bound for these NumPy tensors, not total process RAM or TensorFlow
    activations. Raw CSV frames and the model require additional memory.
    """
    if len(shape) != 3 or any(type(x) is not int or x < 1 for x in shape):
        raise ValueError("Expected a positive (days, minutes, sensors) tensor shape")
    effective_batch_size = config.batch_size if batch_size is None else batch_size
    if type(effective_batch_size) is not int or effective_batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    daily = math.prod(shape) * dtype_bytes
    batches = 2 * effective_batch_size * config.window_width * shape[1] * shape[2] * dtype_bytes
    estimate = daily + batches
    if estimate > config.max_tensor_mb * 1024**2:
        raise MemoryError(
            f"Daily tensor plus two window batches need about {estimate / 1024**2:.1f} MiB; "
            f"max_tensor_mb={config.max_tensor_mb}. Reduce batch size or increase the explicit tensor budget."
        )
    return estimate


def make_training_dataset(
    values: np.ndarray, plan: CausalWindowPlan, rows: np.ndarray,
    targets: np.ndarray, config: Any, seed: int,
) -> Any:
    """Create a deterministic finite tf.data iterator with one prefetched batch."""
    from .models.deep import require_tensorflow

    tf = require_tensorflow()
    rows = np.asarray(rows, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.float32).reshape(-1, 1)
    if len(rows) != len(targets) or not len(rows) or not np.isfinite(targets).all():
        raise ValueError("Training sample indices and finite targets must align")
    first = plan.batch(values, rows[:1], layout=config.window_layout, output_2d=config.model == "textcnn2d")
    sample_shape = first.shape[1:]
    rng = np.random.default_rng(seed)

    def batches() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        order = rng.permutation(len(rows))
        for start in range(0, len(order), config.batch_size):
            selected = order[start:start + config.batch_size]
            X = plan.batch(values, rows[selected], layout=config.window_layout, output_2d=config.model == "textcnn2d")
            yield X.astype(np.float32, copy=False), targets[selected]

    dataset = tf.data.Dataset.from_generator(batches, output_signature=(
        tf.TensorSpec((None, *sample_shape), tf.float32), tf.TensorSpec((None, 1), tf.float32),
    ))
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(math.ceil(len(rows) / config.batch_size)))
    options = tf.data.Options()
    options.experimental_deterministic = True
    options.threading.private_threadpool_size = 1
    dataset = dataset.with_options(options)
    return dataset.prefetch(1)


def predict_batches(model: Any, values: np.ndarray, plan: CausalWindowPlan, rows: np.ndarray, config: Any, batch_size: int) -> np.ndarray:
    """Predict directly in bounded batches without a second full window copy."""
    output = np.empty(len(rows), dtype=np.float64)
    for start in range(0, len(rows), batch_size):
        selected = rows[start:start + batch_size]
        X = plan.batch(values, selected, layout=config.window_layout, output_2d=config.model == "textcnn2d")
        predicted = np.asarray(model(X, training=False), dtype=np.float64)
        if predicted.shape != (len(selected), 1) or not np.isfinite(predicted).all():
            raise ValueError("Deep model returned nonfinite or misaligned output")
        output[start:start + len(selected)] = predicted[:, 0]
    return output
