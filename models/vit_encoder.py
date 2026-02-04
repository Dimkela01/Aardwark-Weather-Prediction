"""Vision Transformer encoder for grid reconstruction.

Expected input shape: (B, H, W, C_in)
Expected output shape: (B, H, W, C_out)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch import nn


@dataclass(frozen=True)
class ViTEncoderConfig:
    """Configuration for the ViT encoder."""

    grid_size: Tuple[int, int]
    in_channels: int
    out_channels: int
    patch_size: int = 2
    embed_dim: int = 192
    depth: int = 4
    num_heads: int = 3
    mlp_ratio: int = 4
    dropout: float = 0.0


class ViTEncoder(nn.Module):
    """Tiny ViT encoder with patchified tokens.

    Args:
        config: ViTEncoderConfig with fixed grid_size (H, W).
    """

    def __init__(self, config: ViTEncoderConfig) -> None:
        super().__init__()
        self.config = config
        h, w = config.grid_size
        p = config.patch_size
        if h % p != 0 or w % p != 0:
            raise ValueError(
                f"Grid size {(h, w)} must be divisible by patch_size={p}."
            )
        self.patch_size = p
        h_p, w_p = h // p, w // p

        self.input_proj = nn.Linear(config.in_channels * p * p, config.embed_dim)

        # Learnable positional embeddings, precomputed once (no per-forward view).
        self.pos_embed = nn.Parameter(torch.zeros(1, h_p * w_p, config.embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim,
            nhead=config.num_heads,
            dim_feedforward=config.embed_dim * config.mlp_ratio,
            dropout=config.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.depth)
        self.output_proj = nn.Linear(config.embed_dim, config.out_channels * p * p)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor with shape (B, H, W, C_in).
        Returns:
            Tensor with shape (B, H, W, C_out).
        """
        if x.dim() != 4:
            raise ValueError("Input must have shape (B, H, W, C)")
        b, h, w, _c = x.shape
        if (h, w) != self.config.grid_size:
            raise ValueError(
                f"Input grid size {(h, w)} does not match config {self.config.grid_size}"
            )

        p = self.patch_size
        h_p, w_p = h // p, w // p
        # (B, H, W, C) -> (B, H/p, W/p, p, p, C) -> (B, N, p*p*C)
        tokens = (
            x.reshape(b, h_p, p, w_p, p, -1)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b, h_p * w_p, -1)
        )
        tokens = self.input_proj(tokens)
        tokens = tokens + self.pos_embed
        tokens = self.encoder(tokens)
        out = self.output_proj(tokens)
        out = (
            out.reshape(b, h_p, w_p, p, p, -1)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b, h, w, -1)
        )
        return out
