"""Dataset builders for end-to-end encoder+processor training."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from data.multilag_dataset import MultiLagRolloutDataset
from data.era5_dataset import NormalizationStats


def build_end2end_datasets(
    train_dir: Path,
    val_dir: Path,
    suffix: str,
    input_norm: NormalizationStats,
    target_norm: NormalizationStats,
    rollout_steps: int,
    rollout_step_hours: int,
) -> Tuple[MultiLagRolloutDataset, MultiLagRolloutDataset]:
    """Create train/val datasets for end-to-end finetuning.

    Returns datasets that yield:
      - x_in_lags: (3, H, W, 3)
      - y_seq: (K+1, H, W, 2)
    """
    train_ds = MultiLagRolloutDataset(
        data_dir=train_dir.as_posix(),
        suffix=suffix,
        input_norm=input_norm,
        target_norm=target_norm,
        rollout_steps=rollout_steps,
        rollout_step_hours=rollout_step_hours,
    )
    val_ds = MultiLagRolloutDataset(
        data_dir=val_dir.as_posix(),
        suffix=suffix,
        input_norm=input_norm,
        target_norm=target_norm,
        rollout_steps=rollout_steps,
        rollout_step_hours=rollout_step_hours,
    )
    return train_ds, val_ds
