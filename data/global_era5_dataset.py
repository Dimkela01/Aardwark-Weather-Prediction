"""Custom dataset for 24-hour (4-step) prediction on global ERA5 data.

Each .npz file in train_global/val_global contains:
  - inputs: (80, 40, 3)
  - targets: (80, 40, 2) containing Z500, T850
  - lat, lon, time metadata

For 24-hour prediction, we create pairs:
  (file[i]['targets'], file[i+4]['targets'])
where i+4 is 4 steps ahead (4 × 6h = 24h)
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple
import os
import numpy as np
import torch
from torch.utils.data import Dataset

from data.era5_dataset import NormalizationStats


class GlobalERA5Dataset(Dataset):
    """Dataset for 24-hour ahead prediction on global ERA5 data.
    
    Creates pairs (x_t, x_{t+24h}) by using files that are 4 timesteps apart.
    
    Args:
        data_dir: Directory containing .npz files (train_global, val_global, etc.)
        normalization: Per-variable mean/std for normalization
        suffix: File suffix (default: ".npz")
        step_offset: Number of timesteps to look ahead (default: 4 for 24h)
    """

    def __init__(
        self,
        data_dir: str,
        normalization: Optional[NormalizationStats] = None,
        suffix: str = ".npz",
        step_offset: int = 4,  # 4 steps × 6h = 24h
    ) -> None:
        self.data_dir = data_dir
        self.normalization = normalization
        self.suffix = suffix
        self.step_offset = step_offset

        # Scan and sort files chronologically
        self.file_paths = self._scan_dir(data_dir, suffix)
        
        if len(self.file_paths) <= step_offset:
            raise ValueError(
                f"Need at least {step_offset + 1} files for {step_offset}-step offset. "
                f"Got {len(self.file_paths)} files."
            )

        print(f"Loaded {len(self.file_paths)} files from {data_dir}")
        print(f"Creating pairs with step_offset={step_offset} (24-hour prediction)")
        print(f"Total pairs: {len(self.file_paths) - step_offset}")

    @staticmethod
    def _scan_dir(data_dir: str, suffix: str) -> List[str]:
        """Return sorted file paths from a directory matching the suffix."""
        paths = [
            os.path.join(data_dir, f)
            for f in os.listdir(data_dir)
            if f.endswith(suffix)
        ]
        paths.sort()
        return paths

    @staticmethod
    def _load_targets(path: str) -> np.ndarray:
        """Load targets array from .npz file.
        
        Loads file['targets'] and transposes from (lon, lat, C) to (lat, lon, C).
        Returns only the first 2 channels (Z500, T850).
        """
        with np.load(path) as data:
            if 'targets' not in data:
                raise ValueError(f"'targets' not found in {path}")
            arr = data['targets']
            
            # arr shape is (lon, lat, C) - transpose to (lat, lon, C)
            arr = np.transpose(arr, (1, 0, 2))
            
            # Extract only first 2 channels (Z500, T850)
            arr = arr[..., :2]
            
            return arr

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        """Apply per-variable normalization: (x - mean) / std"""
        if self.normalization is None:
            return x
        mean = np.asarray(self.normalization.mean, dtype=x.dtype)
        std = np.asarray(self.normalization.std, dtype=x.dtype)
        return (x - mean) / std

    def __len__(self) -> int:
        """Number of valid pairs (excluding last step_offset files)."""
        return len(self.file_paths) - self.step_offset

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a 24-hour prediction pair.
        
        Args:
            idx: Index in range [0, len(self)-1]
            
        Returns:
            (x_t, x_{t+24h}) as torch tensors with shape (H=40, W=80, C=2)
        """
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range [0, {len(self)-1}]")

        # Get files for current time and 24h ahead
        path_t = self.file_paths[idx]
        path_t_plus_24h = self.file_paths[idx + self.step_offset]

        # Load targets (Z500, T850 only)
        x_t = self._load_targets(path_t)
        x_t_plus_24h = self._load_targets(path_t_plus_24h)

        # Normalize
        x_t = self._normalize(x_t)
        x_t_plus_24h = self._normalize(x_t_plus_24h)

        # Convert to torch tensors
        x_t_tensor = torch.tensor(x_t, dtype=torch.float32)
        x_t_plus_24h_tensor = torch.tensor(x_t_plus_24h, dtype=torch.float32)

        return x_t_tensor, x_t_plus_24h_tensor
