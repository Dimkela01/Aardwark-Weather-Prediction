"""Synthetic observation generator.

Creates sparse observations from a full grid using random point sampling
and optional block masking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class ObservationConfig:
    """Configuration for synthetic observations.

    Args:
        num_points: Number of random points to keep (per sample).
        block_size: Tuple (block_h, block_w) for block masking.
        p_point: Probability of applying point sampling.
        p_block: Probability of applying block masking.
        noise_std: Standard deviation of Gaussian noise added to observed pixels.
    """

    num_points: int = 128
    block_size: Tuple[int, int] = (8, 8)
    p_point: float = 0.8
    p_block: float = 0.5
    noise_std: float = 0.0


class SyntheticObservationGenerator:
    """Generate synthetic observations from a full grid x_t.

    Input:
        x_t tensor with shape (H, W, C) and C=2.

    Output:
        x_obs: observed tensor with same shape as x_t.
        mask: boolean mask with shape (H, W, 1), True where observed.

    Notes:
        - Mask is kept boolean for correctness and later cast to float when
          concatenating into encoder inputs.
        - Noise (if configured) is applied only on observed pixels after the
          final mask is computed.
    """

    def __init__(self, config: ObservationConfig | None = None) -> None:
        self.config = config or ObservationConfig()

    def __call__(self, x_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x_t.dim() != 3:
            raise ValueError("x_t must have shape (H, W, C)")
        h, w, _c = x_t.shape

        mask = torch.ones((h, w, 1), dtype=torch.bool, device=x_t.device)

        # Random point sampling: keep only num_points locations.
        if torch.rand(()) < self.config.p_point:
            mask = torch.zeros((h, w, 1), dtype=torch.bool, device=x_t.device)
            num_points = min(self.config.num_points, h * w)
            flat_indices = torch.randperm(h * w, device=x_t.device)[:num_points]
            rows = flat_indices // w
            cols = flat_indices % w
            mask[rows, cols, 0] = True

        # Block masking: zero out a contiguous block.
        if torch.rand(()) < self.config.p_block:
            block_h, block_w = self.config.block_size
            block_h = min(block_h, h)
            block_w = min(block_w, w)
            top = torch.randint(0, h - block_h + 1, (1,), device=x_t.device).item()
            left = torch.randint(0, w - block_w + 1, (1,), device=x_t.device).item()
            mask[top : top + block_h, left : left + block_w, 0] = False

        mask_f = mask.to(x_t.dtype)
        if self.config.noise_std > 0.0:
            noise = torch.randn_like(x_t) * self.config.noise_std
            x_obs = (x_t + noise) * mask_f
        else:
            x_obs = x_t * mask_f
        return x_obs, mask


def concat_obs_and_mask(x_obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Concatenate observed fields and mask for encoder input.

    Args:
        x_obs: Observed tensor with shape (H, W, C) or (B, H, W, C).
        mask: Boolean mask with shape (H, W, 1) or (B, H, W, 1).

    Returns:
        Tensor with shape (H, W, C+1) or (B, H, W, C+1),
        where mask is cast to float (0/1).
    """
    if x_obs.dim() not in (3, 4) or mask.dim() not in (3, 4):
        raise ValueError(
            "x_obs and mask must have shape (H, W, C)/(H, W, 1) or "
            "(B, H, W, C)/(B, H, W, 1)"
        )
    if x_obs.dim() != mask.dim():
        raise ValueError("x_obs and mask must have the same number of dimensions")
    if mask.shape[-1] != 1:
        raise ValueError("mask last dimension must be 1")
    if x_obs.shape[:-1] != mask.shape[:-1]:
        raise ValueError("mask must match x_obs spatial (and batch) dims")
    mask_f = mask.to(dtype=x_obs.dtype)
    return torch.cat([x_obs, mask_f], dim=-1)
