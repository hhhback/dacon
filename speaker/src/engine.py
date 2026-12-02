"""Notebook training, validation and argmax inference loops."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from .datasets import validate_token_batch


def _move_inputs(inputs: Mapping[str, torch.Tensor], device: Any) -> dict[str, torch.Tensor]:
    """Move a batch without squeezing away a length-one sequence dimension."""
    validate_token_batch(inputs)
    return {key: value.to(device) for key, value in inputs.items()}


def _move_labels(labels: torch.Tensor, device: Any) -> torch.Tensor:
    """Reject invalid class ID tensors before device transfer or CE loss."""
    if not isinstance(labels, torch.Tensor) or labels.ndim != 1 or labels.dtype != torch.long:
        raise ValueError("Labels must be a one-dimensional torch.long tensor of class IDs.")
    return labels.to(device)


def _validate_logits(
    logits: torch.Tensor, labels: torch.Tensor | None, model: nn.Module, batch_size: int,
) -> None:
    """Reject invalid output shapes and class indices before loss calculation."""
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or logits.shape[1] < 1:
        raise ValueError("Expected a two-dimensional model output with at least one column.")
    if logits.shape[0] != batch_size:
        raise ValueError("Model output row count does not match the input batch.")
    if not logits.is_floating_point():
        raise ValueError("Model output must have a floating-point dtype.")
    expected = getattr(model, "num_labels", None)
    if isinstance(expected, bool) or not isinstance(expected, int) or expected < 1:
        raise ValueError("The model must declare a positive integer num_labels.")
    if getattr(model, "model_output", "classifier") == "classifier" and logits.shape[1] != expected:
        raise ValueError(f"Classifier width {logits.shape[1]} does not match {expected} labels.")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Model output contains NaN or infinite values.")
    if labels is not None:
        if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
            raise ValueError("Each model output row must have exactly one label.")
        if labels.dtype != torch.long:
            raise ValueError("Labels must have dtype torch.long.")
        if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= min(expected, logits.shape[1])):
            raise ValueError("Encoded labels lie outside the declared class or model output range.")


def validate(model: nn.Module, loader: Iterable[Any], device: Any) -> tuple[float, float]:
    """Compute the original mean-of-batch CE loss and micro F1.

    Args:
        model: Speaker classifier or notebook-pooling compatibility model.
        loader: Validation batches containing token dictionaries and labels.
        device: Selected torch.device.

    Returns:
        Mean batch loss and micro F1, as in notebook cell 15.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss().to(device)
    losses: list[float] = []
    predictions: list[int] = []
    actual: list[int] = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = _move_inputs(inputs, device)
            labels = _move_labels(labels, device)
            logits = model(inputs)
            _validate_logits(logits, labels, model, inputs["input_ids"].shape[0])
            loss = criterion(logits, labels)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise ValueError("Validation loss is not finite.")
            losses.append(loss_value)
            predictions.extend(logits.argmax(1).detach().cpu().tolist())
            actual.extend(labels.detach().cpu().tolist())
    if not losses:
        raise ValueError("The validation DataLoader is empty.")
    return float(np.mean(losses)), float(f1_score(actual, predictions, average="micro"))


def fit(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: Iterable[Any],
    val_loader: Iterable[Any],
    device: Any,
    epochs: int,
    on_improvement: Callable[[nn.Module, int, float], None] | None = None,
) -> tuple[list[dict[str, Any]], int, float]:
    """Run the source training loop with its disabled scheduler.

    Args:
        model: Model to train in place.
        optimizer: Configured AdamW optimizer.
        train_loader: Shuffled training batches.
        val_loader: Ordered validation batches.
        device: Selected torch.device.
        epochs: Positive number of epochs.
        on_improvement: Callback for saving a better validation checkpoint.

    Returns:
        Epoch history, best epoch, and best micro F1. The caller restores the
        saved best checkpoint; the in-memory model remains at the final epoch.
    """
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer.")
    model.to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    best_score = -math.inf
    best_epoch = 0
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses: list[float] = []
        for inputs, labels in train_loader:
            inputs = _move_inputs(inputs, device)
            labels = _move_labels(labels, device)
            optimizer.zero_grad()
            logits = model(inputs)
            _validate_logits(logits, labels, model, inputs["input_ids"].shape[0])
            loss = criterion(logits, labels)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise ValueError("Training loss is not finite.")
            loss.backward()
            optimizer.step()
            losses.append(loss_value)
        if not losses:
            raise ValueError("The training DataLoader is empty.")
        val_loss, val_score = validate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss, "val_micro_f1": val_score}
        history.append(row)
        print(
            f"Epoch [{epoch}], Train Loss : [{row['train_loss']:.5f}] "
            f"Val Loss : [{val_loss:.5f}] Val Score : [{val_score:.5f}]",
            flush=True,
        )
        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            if on_improvement is not None:
                on_improvement(model, epoch, val_score)
    return history, best_epoch, best_score


def predict(model: nn.Module, loader: Iterable[Any], device: Any, num_labels: int) -> list[int]:
    """Apply the original ordered argmax inference, checking class IDs.

    Args:
        model: Restored best model.
        loader: Nonshuffled inference batches.
        device: Selected torch.device.
        num_labels: Number of entries in the saved label mapping.

    Returns:
        Encoded class IDs in input order.

    Raises:
        ValueError: Predictions cannot be decoded through the label mapping.
    """
    if isinstance(num_labels, bool) or not isinstance(num_labels, int) or num_labels < 1:
        raise ValueError("num_labels must be a positive integer.")
    if getattr(model, "num_labels", None) != num_labels:
        raise ValueError("The model class count differs from the saved label mapping.")
    model.eval()
    predictions: list[int] = []
    with torch.no_grad():
        for inputs in loader:
            inputs = _move_inputs(inputs, device)
            logits = model(inputs)
            _validate_logits(logits, None, model, inputs["input_ids"].shape[0])
            batch_predictions = logits.argmax(1).detach().cpu().tolist()
            if any(index < 0 or index >= num_labels for index in batch_predictions):
                raise ValueError(
                    "Predictions lie outside the saved label mapping. The source's "
                    "notebook-pooling output uses hidden dimensions as class IDs; "
                    "train with --model-output classifier for valid classification."
                )
            predictions.extend(batch_predictions)
    if not predictions:
        raise ValueError("The inference DataLoader is empty.")
    return predictions
