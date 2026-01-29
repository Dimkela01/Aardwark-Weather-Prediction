"""Helpers to bridge encoder output to processor input."""

from __future__ import annotations

import torch


def encoder_to_processor(x: torch.Tensor) -> torch.Tensor:
    """Transpose (H, W) -> (W, H) for processor compatibility.

    Expected input: (B, H, W, C)
    Output: (B, W, H, C)
    """
    if x.dim() != 4:
        raise ValueError("x must have shape (B, H, W, C)")
    return x.permute(0, 2, 1, 3)


def processor_to_encoder(x: torch.Tensor) -> torch.Tensor:
    """Transpose (W, H) -> (H, W) to return to encoder convention.

    Expected input: (B, W, H, C)
    Output: (B, H, W, C)
    """
    if x.dim() != 4:
        raise ValueError("x must have shape (B, W, H, C)")
    return x.permute(0, 2, 1, 3)
