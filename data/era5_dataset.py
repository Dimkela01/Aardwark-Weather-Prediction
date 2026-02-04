"""ERA5 dataset utilities.

Assumptions:
- Each timestep is stored as a single .npy or .npz file on disk.
- Files are stored with shape (lon, lat, C) and are transposed to (lat, lon, C) on load.
- After loading, each sample has shape (H, W, C) where H=lat, W=lon, and C=2.
- Variables are ordered consistently across all files (e.g., [Z500, T850]).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class NormalizationStats:
    """Per-variable normalization statistics.

    mean and std are sequences of length C (C=2).
    """

    mean: Sequence[float]
    std: Sequence[float]


class ERA5Dataset(Dataset):
    """Dataset that returns consecutive (x_t, x_{t+1}) pairs.

    Args:
        file_paths: Ordered list of files, one per timestep.
        data_dir: Directory containing files; used with `suffix` if file_paths
            is not provided.
        suffix: File suffix to match when scanning data_dir (default: ".npy").
        normalization: Per-variable mean/std used for normalization.
        npz_key: Optional key to select a specific array from .npz files.
        transpose: Whether to transpose (lon, lat, C) -> (lat, lon, C).

    Returns:
        x_t, x_t_plus_1 tensors with shape (H, W, C) in torch.float32.
    """

    def __init__(
        self,
        file_paths: Optional[Sequence[str]] = None,
        data_dir: Optional[str] = None,
        suffix: str = ".npy",
        normalization: Optional[NormalizationStats] = None,
        npz_key: Optional[str] = None,
        transpose: bool = True,
        step_offset: int = 1,
    ) -> None:
        if file_paths is None:
            if data_dir is None:
                raise ValueError("Provide either file_paths or data_dir.")
            file_paths = self._scan_dir(data_dir, suffix)
        if step_offset < 1:
            raise ValueError("step_offset must be >= 1.")
        if len(file_paths) <= step_offset:
            raise ValueError(
                f"Need at least {step_offset + 1} timesteps to form pairs."
            )

        self.file_paths: List[str] = list(file_paths)
        self.normalization = normalization
        self.npz_key = npz_key
        self.transpose = transpose
        self.step_offset = step_offset

        if normalization is not None:
            if len(normalization.mean) != 2 or len(normalization.std) != 2:
                raise ValueError("NormalizationStats must be length 2 for C=2.")

    @staticmethod
    def _scan_dir(data_dir: str, suffix: str) -> List[str]:
        """Return sorted file paths from a directory matching the suffix."""
        import os

        paths = [
            os.path.join(data_dir, f)
            for f in os.listdir(data_dir)
            if f.endswith(suffix)
        ]
        paths.sort()
        return paths

    @staticmethod
    def _load_array(path: str, npz_key: Optional[str], transpose: bool) -> np.ndarray:
        """Load array from .npy or .npz file.

        For .npz, uses the first array in the archive.
        Note: Transposes (lon, lat, C) to (lat, lon, C) to match convention.
        """
        if path.endswith(".npz"):
            with np.load(path) as data:
                if len(data.files) == 0:
                    raise ValueError(f"Empty npz archive: {path}")
                if npz_key is not None:
                    if npz_key not in data:
                        raise KeyError(f"Key '{npz_key}' not found in {path}")
                    arr = data[npz_key]
                else:
                    arr = data[data.files[0]]
        else:
            arr = np.load(path)
        if transpose:
            return np.transpose(arr, (1, 0, 2))
        return arr

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        """Apply per-variable normalization (x - mean) / std."""
        if self.normalization is None:
            return x
        mean = np.asarray(self.normalization.mean, dtype=x.dtype)
        std = np.asarray(self.normalization.std, dtype=x.dtype)
        return (x - mean) / std

    def __len__(self) -> int:  # type: ignore[override]
        return len(self.file_paths) - self.step_offset

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        path_t = self.file_paths[idx]
        path_t1 = self.file_paths[idx + self.step_offset]

        x_t = self._load_array(path_t, self.npz_key, self.transpose)
        x_t1 = self._load_array(path_t1, self.npz_key, self.transpose)

        x_t = self._normalize(x_t)
        x_t1 = self._normalize(x_t1)

        x_t_tensor = torch.tensor(x_t, dtype=torch.float32)
        x_t1_tensor = torch.tensor(x_t1, dtype=torch.float32)

        return x_t_tensor, x_t1_tensor
