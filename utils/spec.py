"""Central project specification constants.

This module captures the shared assumptions used across the codebase:
- Variables (order matters for channels).
- Tensor shape conventions.
- Train/val/test split years.
- Observation input channel layout.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# Variable order must match the channel order in saved tensors.
VARIABLES: Tuple[str, str] = ("Z500", "T850")

# ERA5 grid tensors are stored as (H, W, C).
GRID_SHAPE_ORDER: Tuple[str, str, str] = ("H", "W", "C")

# C is fixed to 2 because we use two variables: Z500 and T850.
NUM_CHANNELS: int = len(VARIABLES)

# Encoder input is concat(x_obs, mask_float, lag_onehot) -> (H, W, 15).
# x_obs: 3 input vars, mask: 3 channels, lag_onehot: 3 vars * 3 lags = 9.
ENCODER_INPUT_CHANNELS: int = 15

# Year-based split definition (inclusive ranges).
SPLITS: Dict[str, Tuple[int, int]] = {
    "train": (2014, 2017),
    "val": (2018, 2018),
    "test": (2019, 2019),
}


def years_for_split(split: str) -> List[int]:
    """Return a list of years for a named split.

    This keeps split logic centralized so other modules can rely on the same
    convention without hardcoding year ranges.
    """
    if split not in SPLITS:
        raise KeyError(f"Unknown split '{split}'. Expected one of {list(SPLITS)}.")
    start, end = SPLITS[split]
    return list(range(start, end + 1))
