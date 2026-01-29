"""Data module for ERA5 and synthetic observations."""

from .era5_dataset import ERA5Dataset, NormalizationStats
from .multilag_dataset import MultiLagERA5Dataset, MultiLagRolloutDataset
from .synthetic_observations import (
    ObservationConfig,
    SyntheticObservationGenerator,
    concat_obs_and_mask,
)

__all__ = [
    "ERA5Dataset",
    "NormalizationStats",
    "MultiLagERA5Dataset",
    "MultiLagRolloutDataset",
    "ObservationConfig",
    "SyntheticObservationGenerator",
    "concat_obs_and_mask",
]
