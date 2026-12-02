"""Backbone, all-token mean pooling, and the existing linear classifier."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .datasets import validate_token_batch


class BertPoolingCLS(nn.Module):
    """Keep notebook mean pooling and make its output choice explicit.

    The historical class name is preserved, but the notebook does not use CLS
    pooling: it averages every token position, including padded positions.

    Args:
        num_labels: Number of encoded target labels.
        pretrained_model: Hugging Face repository ID or local model directory.
        backbone: Optional preconstructed model, useful for local restoration.
        model_output: ``classifier`` fixes the original forward return error;
            ``notebook-pooling`` returns the embedding as in the source.
        revision: Optional immutable revision/tag for the remote backbone.
        cache_dir: Optional Hugging Face cache directory.
        local_files_only: Load only locally available pretrained files.
    """

    def __init__(
        self,
        num_labels: int,
        pretrained_model: str | None = None,
        *,
        backbone: nn.Module | None = None,
        model_output: str = "classifier",
        revision: str | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(num_labels, bool) or not isinstance(num_labels, int) or num_labels < 1:
            raise ValueError("num_labels must be a positive integer.")
        if model_output not in {"classifier", "notebook-pooling"}:
            raise ValueError("model_output must be classifier or notebook-pooling.")
        if backbone is None:
            if not pretrained_model:
                raise ValueError("pretrained_model or backbone is required.")
            from transformers import AutoModel

            options: dict[str, Any] = {
                "local_files_only": local_files_only,
                "trust_remote_code": False,
            }
            if revision is not None:
                options["revision"] = revision
            if cache_dir is not None:
                options["cache_dir"] = cache_dir
            backbone = AutoModel.from_pretrained(pretrained_model, **options)
        self.bert = backbone
        hidden_size = getattr(getattr(self.bert, "config", None), "hidden_size", None)
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 1:
            raise ValueError("The backbone config must expose a positive hidden_size.")
        self.hidden_size = hidden_size
        self.num_labels = num_labels
        self.model_output = model_output
        self.classifier = nn.Linear(hidden_size, num_labels)
        signature = inspect.signature(self.bert.forward)
        self._accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()
        )
        self._forward_fields = set(signature.parameters)
        if not self._accepts_kwargs and not {"input_ids", "attention_mask"}.issubset(self._forward_fields):
            raise ValueError("The backbone forward must accept input_ids and attention_mask.")

    def forward(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Return class logits or the explicitly requested notebook embedding.

        Args:
            inputs: Tokenized ``input_ids``, ``attention_mask`` and optional
                ``token_type_ids`` from the dataset.

        Returns:
            A tensor shaped (batch, labels) or (batch, hidden_size).
        """
        batch_size, sequence_length = validate_token_batch(inputs)
        fields = {k: inputs[k] for k in ("input_ids", "attention_mask", "token_type_ids") if k in inputs}
        if not self._accepts_kwargs:
            fields = {k: v for k, v in fields.items() if k in self._forward_fields}
        outputs = self.bert(**fields)
        try:
            hidden_states = outputs[0]
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError("The backbone must return its last hidden state as output[0].") from exc
        expected_shape = (batch_size, sequence_length, self.hidden_size)
        if not isinstance(hidden_states, torch.Tensor) or tuple(hidden_states.shape) != expected_shape:
            raise ValueError(f"Backbone hidden state must have shape {expected_shape}.")
        if not hidden_states.is_floating_point():
            raise ValueError("Backbone hidden state must have a floating-point dtype.")
        # Intentionally retain the source's padding-inclusive mean, not a
        # masked mean or selection of the CLS token.
        pooled = torch.mean(hidden_states, dim=1)
        logits = self.classifier(pooled)
        return pooled if self.model_output == "notebook-pooling" else logits
