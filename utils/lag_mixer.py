"""Lag mixing utility for multi-lag inputs.

Selects a lag independently per variable and constructs:
- x_mixed: (B, H, W, C_in)
- lag_onehot: (B, H, W, C_in * 3)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch


class LagMixer:
    """Mix lagged inputs by selecting a lag per variable.

    Args:
        lag_count: Number of lag options (default: 3 for 6/12/24h).
    """

    def __init__(self, lag_count: int = 3) -> None:
        self.lag_count = lag_count

    def __call__(
        self,
        x_in_lags: torch.Tensor,
        lag_indices: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mix lagged inputs.

        Args:
            x_in_lags: Tensor (B, L, H, W, C_in) where L=lag_count.
            lag_indices: Optional tensor (B, C_in) with chosen lag indices.
            generator: Optional torch.Generator for reproducibility.

        Returns:
            x_mixed: (B, H, W, C_in)
            lag_onehot: (B, H, W, C_in * L)
            lag_indices: (B, C_in)
        """
        if x_in_lags.dim() != 5:
            raise ValueError("x_in_lags must have shape (B, L, H, W, C)")
        b, l, h, w, c = x_in_lags.shape
        if l != self.lag_count:
            raise ValueError(f"Expected {self.lag_count} lags, got {l}")

        if lag_indices is None:
            lag_indices = torch.randint(
                0, self.lag_count, (b, c), device=x_in_lags.device, generator=generator
            )

        # Build one-hot encoding for lag choices per variable.
        lag_onehot = torch.zeros((b, c, self.lag_count), device=x_in_lags.device)
        lag_onehot.scatter_(2, lag_indices.unsqueeze(-1), 1.0)

        # Select mixed input per variable.
        x_mixed = torch.zeros((b, h, w, c), device=x_in_lags.device, dtype=x_in_lags.dtype)
        for var in range(c):
            idx = lag_indices[:, var]  # (B,)
            # Gather per batch index from lag dimension.
            x_var = x_in_lags[:, :, :, :, var]  # (B, L, H, W)
            x_mixed[:, :, :, var] = x_var[torch.arange(b, device=x_in_lags.device), idx]

        # Broadcast lag onehot to grid.
        lag_onehot = lag_onehot.view(b, 1, 1, c, self.lag_count).expand(b, h, w, c, self.lag_count)
        lag_onehot = lag_onehot.reshape(b, h, w, c * self.lag_count)

        return x_mixed, lag_onehot, lag_indices
