"""Tokenization and PyTorch datasets from notebook cells 9 and 23."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any

import torch
from torch.utils.data import Dataset


def validate_token_batch(
    encoded: Mapping[str, torch.Tensor],
    expected_shape: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Validate token tensor shapes/dtypes without reading GPU tensor values.

    Args:
        encoded: Input IDs, attention mask and optional token-type IDs.
        expected_shape: Optional exact (batch, sequence) dimensions.

    Returns:
        The shared batch and sequence dimensions.

    Raises:
        ValueError: A field is missing, malformed or has an incompatible dtype.
    """
    if not isinstance(encoded, Mapping):
        raise ValueError("Token inputs must be a mapping of tensor fields.")
    if not {"input_ids", "attention_mask"}.issubset(encoded):
        raise ValueError("Token inputs require input_ids and attention_mask.")
    ids = encoded["input_ids"]
    if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or min(ids.shape) < 1:
        raise ValueError("input_ids must have nonempty (batch, sequence) dimensions.")
    shape = tuple(ids.shape)
    if expected_shape is not None and shape != expected_shape:
        raise ValueError(f"Tokenizer returned shape {shape}; expected {expected_shape}.")
    for name, tensor in encoded.items():
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
            raise ValueError(f"Token field {name} must be a tensor with shape {shape}.")
        allowed = (torch.int32, torch.int64, torch.bool) if name == "attention_mask" else (torch.int32, torch.int64)
        if tensor.dtype not in allowed:
            raise ValueError(f"Token field {name} has unsupported dtype {tensor.dtype}.")
    return shape


class SpeakerDataset(Dataset):
    """Tokenize sentences with the notebook's exact encode_plus options.

    Args:
        sentences: Preprocessed ``PP_SEN`` text in its intended row order.
        tokenizer: An already loaded Hugging Face tokenizer.
        max_length: Fixed padded/truncated token count.
        labels: Optional encoded target IDs, one per sentence.
    """

    def __init__(
        self,
        sentences: Sequence[str],
        tokenizer: Any,
        max_length: int,
        labels: Sequence[int] | None = None,
    ) -> None:
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
            raise ValueError("max_length must be a positive integer.")
        if isinstance(sentences, (str, bytes)):
            raise ValueError("sentences must be a sequence of strings, not one string.")
        self.sentences = list(sentences)
        if not self.sentences:
            raise ValueError("The dataset must contain at least one sentence.")
        if any(not isinstance(text, str) for text in self.sentences):
            raise ValueError("Every PP_SEN value must be a string.")
        if labels is not None and len(labels) != len(self.sentences):
            raise ValueError("The numbers of sentences and labels must match.")
        if not callable(getattr(tokenizer, "encode_plus", None)):
            raise ValueError("tokenizer must provide an encode_plus method.")
        if labels is None:
            self.labels = None
        else:
            encoded_labels = list(labels)
            if any(
                isinstance(label, bool) or not isinstance(label, Integral)
                or label < 0 or label > 2**63 - 1
                for label in encoded_labels
            ):
                raise ValueError("Encoded labels must be nonnegative integers, not booleans or floats.")
            self.labels = torch.tensor(encoded_labels, dtype=torch.long)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __getitem__(self, index: int) -> Any:
        """Return encoded token tensors and, when supplied, the class ID."""
        encoded = self.tokenizer.encode_plus(
            self.sentences[index],
            add_special_tokens=True,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
            return_token_type_ids=True,
            return_attention_mask=True,
        )
        validate_token_batch(encoded, expected_shape=(1, self.max_length))
        # Tokenization runs on CPU before batching, so these checks do not add
        # a GPU synchronization to every forward call.
        if bool((encoded["input_ids"] < 0).any()):
            raise ValueError("Tokenizer input_ids must not contain negative IDs.")
        mask = encoded["attention_mask"]
        if bool(((mask != 0) & (mask != 1)).any()) or not bool(mask.any()):
            raise ValueError("attention_mask must contain 0/1 values and at least one valid token.")
        # Remove only the tokenizer batch dimension. np.squeeze in the source
        # also removes the sequence dimension when max_length == 1.
        result = {name: value.squeeze(0) for name, value in encoded.items()}
        if self.labels is None:
            return result
        return result, self.labels[index]

    def __len__(self) -> int:
        """Return the number of input rows."""
        return len(self.sentences)


class TrainDataset(SpeakerDataset):
    """Named supervised counterpart of the notebook's TrainDataset."""


class TestDataset(SpeakerDataset):
    """Named inference counterpart; construct without labels."""
