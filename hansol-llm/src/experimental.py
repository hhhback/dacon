"""Callable ViT/contrastive experiments from test.ipynb; separate from RAG.

The final, complete VisionTransformer definition is retained. Scratch tensor
allocations, the earlier incomplete definition and shape prints are omitted.
"""
from __future__ import annotations

import math
from collections import OrderedDict

import torch
from torch import nn


class QuickGELU(nn.Module):
    """The notebook's sigmoid approximation to GELU."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply x * sigmoid(1.702 * x)."""
        return x * torch.sigmoid(1.702 * x)


class LayerNorm(nn.LayerNorm):
    """Evaluate LayerNorm in float32, then restore the input dtype."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize with the original float32 intermediate."""
        return super().forward(x.to(torch.float32)).to(x.dtype)


class ResidualAttentionBlock(nn.Module):
    """Sequence-first attention followed by a fourfold-width MLP."""

    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor | None = None) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.attn_mask = attn_mask
        self.ln_1 = LayerNorm(d_model)
        self.ln_2 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model)),
        ]))

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        """Apply self-attention with the original mask casting semantics."""
        mask = self.attn_mask
        if mask is not None:
            mask = mask.to(dtype=x.dtype, device=x.device)
        return self.attn(x, x, x, need_weights=False, attn_mask=mask)[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate residuals without in-place writes that can break autograd."""
        x = x + self.attention(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    """Stack the notebook's residual blocks for (sequence, batch, width) data."""

    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor | None = None) -> None:
        super().__init__()
        self.width, self.layers = width, layers
        self.resblocks = nn.Sequential(*[
            ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply all sequence-first residual blocks."""
        return self.resblocks(x)


class VisionTransformer(nn.Module):
    """Preserve the final ViT definition and its final instantiation defaults.

    Args:
        input_resolution: Image height and width.
        patch_size: Convolution kernel and stride.
        width: Hidden token width.
        layers: Number of residual attention blocks.
        heads: Number of attention heads per block.
        output_dim: Projected CLS embedding dimension.
    """

    def __init__(self, input_resolution: int = 256, patch_size: int = 16, width: int = 256,
                 layers: int = 6, heads: int = 8, output_dim: int = 1024) -> None:
        super().__init__()
        self.input_resolution, self.output_dim = input_resolution, output_dim
        self.conv1 = nn.Conv2d(3, width, patch_size, stride=patch_size, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)
        self.transformer = Transformer(width, layers, heads)
        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of (3, resolution, resolution) images to CLS embeddings."""
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1)
        x = self.ln_pre(x + self.positional_embedding.to(x.dtype))
        x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = self.ln_post(x[:, 0, :])
        return x @ self.proj if self.proj is not None else x


def causal_mask(length: int = 100) -> torch.Tensor:
    """Return the unused upper-triangular bool mask from cell 4.

    The original attention block casts this to 0/1 float bias if supplied;
    this helper is not connected to the ViT and does not change that behavior.
    """
    return torch.ones((length, length), dtype=torch.bool).triu(1)


def rotary_frequencies(dim: int = 1024, max_seq_len: int = 150, device: str = "cpu") -> torch.Tensor:
    """Calculate the original duplicated angles; no rotary transform is applied."""
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=device).float() / dim))
    seq = torch.arange(max_seq_len, device=device, dtype=inv_freq.dtype)
    frequencies = torch.einsum("i,j->ij", seq, inv_freq)
    return torch.cat((frequencies, frequencies), dim=-1)


class ContrastiveExperiment(nn.Module):
    """Preserve normalized similarities and the image-only CE evaluated in cell 20."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / temperature))

    def forward(self, image: torch.Tensor, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return image logits, transposed text logits and image-to-text loss.

        Args:
            image: Matched image embeddings shaped (batch, width).
            text: Matched text embeddings with the same shape.

        Returns:
            Both similarity matrices and the original single-direction CE.
        """
        image_features = image / image.norm(dim=1, keepdim=True)
        text_features = text / text.norm(dim=1, keepdim=True)
        logits_per_image = self.logit_scale.exp() * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()
        ground_truth = torch.arange(image.shape[0], device=image.device)
        loss = nn.functional.cross_entropy(logits_per_image, ground_truth)
        return logits_per_image, logits_per_text, loss
