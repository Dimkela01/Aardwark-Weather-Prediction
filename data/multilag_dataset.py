"""Multi-lag ERA5 dataset for encoder task.

Each file contains:
  inputs: (H, W, 3) for [MSLP, T2M, TCWV or Q850]
  targets: (H, W, 2) for [Z500, T850]
  lat: (H,), lon: (W,), time: ISO string

The dataset returns lagged input tensors for 6/12/24 hours before t0
and the targets at t0.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .era5_dataset import NormalizationStats


@dataclass(frozen=True)
class LaggedSamplePaths:
    """Paths for one sample with t0 and lagged inputs."""

    t0: Path
    lag6: Path
    lag12: Path
    lag24: Path


@dataclass(frozen=True)
class RolloutSamplePaths:
    """Paths for one sample with lagged inputs and rollout targets."""

    t0: Path
    lag6: Path
    lag12: Path
    lag24: Path
    t_future: Tuple[Path, ...]


class MultiLagERA5Dataset(Dataset):
    """Dataset that returns lagged inputs and targets for encoder training.

    Args:
        data_dir: Directory with 6-hourly .npz files.
        suffix: File suffix (default: ".npz").
        input_norm: Normalization stats for inputs (length 3).
        target_norm: Normalization stats for targets (length 2).
        lag_hours: Tuple of lag hours (default: (6, 12, 24)).

    Returns:
        x_in_lags: Tensor (3, H, W, 3) ordered by lag_hours.
        y_t0: Tensor (H, W, 2)
    """

    def __init__(
        self,
        data_dir: str,
        suffix: str = ".npz",
        input_norm: Optional[NormalizationStats] = None,
        target_norm: Optional[NormalizationStats] = None,
        lag_hours: Tuple[int, int, int] = (6, 12, 24),
    ) -> None:
        self.data_dir = Path(data_dir)
        self.suffix = suffix
        self.input_norm = input_norm
        self.target_norm = target_norm
        self.lag_hours = lag_hours

        self._time_to_path: Dict[datetime, Path] = {}
        self._samples: List[LaggedSamplePaths] = []

        self._index_files()
        self._build_samples()

        if not self._samples:
            raise ValueError("No valid samples found with full lag history.")

    def _index_files(self) -> None:
        files = sorted([p for p in self.data_dir.iterdir() if p.suffix == self.suffix])
        if not files:
            raise ValueError(f"No files found in {self.data_dir} with suffix {self.suffix}")

        for path in files:
            t = self._parse_time_from_name(path.name)
            if t is None:
                t = self._load_time_from_file(path)
            self._time_to_path[t] = path

    def _build_samples(self) -> None:
        times = sorted(self._time_to_path.keys())
        for t0 in times:
            lag6 = t0 - timedelta(hours=self.lag_hours[0])
            lag12 = t0 - timedelta(hours=self.lag_hours[1])
            lag24 = t0 - timedelta(hours=self.lag_hours[2])
            if lag6 in self._time_to_path and lag12 in self._time_to_path and lag24 in self._time_to_path:
                self._samples.append(
                    LaggedSamplePaths(
                        t0=self._time_to_path[t0],
                        lag6=self._time_to_path[lag6],
                        lag12=self._time_to_path[lag12],
                        lag24=self._time_to_path[lag24],
                    )
                )

    @staticmethod
    def _parse_time_from_name(name: str) -> Optional[datetime]:
        """Parse time from filename like YYYYMMDD_HHMM.npz."""
        try:
            stem = Path(name).stem
            date_str, time_str = stem.split("_")
            return datetime.strptime(date_str + time_str, "%Y%m%d%H%M")
        except Exception:
            return None

    @staticmethod
    def _load_time_from_file(path: Path) -> datetime:
        with np.load(path) as data:
            if "time" not in data:
                raise ValueError(f"Missing 'time' in {path}")
            return datetime.fromisoformat(str(data["time"]))

    @staticmethod
    def _load_inputs_targets(path: Path) -> Tuple[np.ndarray, np.ndarray]:
        with np.load(path) as data:
            if "inputs" not in data or "targets" not in data:
                raise ValueError(f"Expected 'inputs' and 'targets' in {path}")
            return data["inputs"], data["targets"]

    @staticmethod
    def _normalize(x: np.ndarray, stats: Optional[NormalizationStats]) -> np.ndarray:
        if stats is None:
            return x
        mean = np.asarray(stats.mean, dtype=x.dtype)
        std = np.asarray(stats.std, dtype=x.dtype)
        return (x - mean) / std

    def __len__(self) -> int:  # type: ignore[override]
        return len(self._samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        sample = self._samples[idx]

        x6, _y6 = self._load_inputs_targets(sample.lag6)
        x12, _y12 = self._load_inputs_targets(sample.lag12)
        x24, _y24 = self._load_inputs_targets(sample.lag24)
        _x0, y0 = self._load_inputs_targets(sample.t0)

        x6 = self._normalize(x6, self.input_norm)
        x12 = self._normalize(x12, self.input_norm)
        x24 = self._normalize(x24, self.input_norm)
        y0 = self._normalize(y0, self.target_norm)

        x_in_lags = np.stack([x6, x12, x24], axis=0)  # (3, H, W, 3)

        x_in_lags_t = torch.tensor(x_in_lags, dtype=torch.float32)
        y0_t = torch.tensor(y0, dtype=torch.float32)
        return x_in_lags_t, y0_t


class MultiLagRolloutDataset(Dataset):
    """Dataset that returns lagged inputs and a rollout target sequence.

    Args:
        data_dir: Directory with 6-hourly .npz files.
        suffix: File suffix (default: ".npz").
        input_norm: Normalization stats for inputs (length 3).
        target_norm: Normalization stats for targets (length 2).
        lag_hours: Tuple of lag hours (default: (6, 12, 24)).
        rollout_steps: Number of future steps to return (K).
        rollout_step_hours: Hours between rollout steps (default: 24).

    Returns:
        x_in_lags: Tensor (3, H, W, 3) ordered by lag_hours.
        y_seq: Tensor (K+1, H, W, 2), where y_seq[0] is t0.
    """

    def __init__(
        self,
        data_dir: str,
        suffix: str = ".npz",
        input_norm: Optional[NormalizationStats] = None,
        target_norm: Optional[NormalizationStats] = None,
        lag_hours: Tuple[int, int, int] = (6, 12, 24),
        rollout_steps: int = 2,
        rollout_step_hours: int = 24,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.suffix = suffix
        self.input_norm = input_norm
        self.target_norm = target_norm
        self.lag_hours = lag_hours
        self.rollout_steps = rollout_steps
        self.rollout_step_hours = rollout_step_hours

        self._time_to_path: Dict[datetime, Path] = {}
        self._samples: List[RolloutSamplePaths] = []

        self._index_files()
        self._build_samples()

        if not self._samples:
            raise ValueError("No valid samples found with full lag/rollout history.")

    def _index_files(self) -> None:
        files = sorted([p for p in self.data_dir.iterdir() if p.suffix == self.suffix])
        if not files:
            raise ValueError(f"No files found in {self.data_dir} with suffix {self.suffix}")

        for path in files:
            t = MultiLagERA5Dataset._parse_time_from_name(path.name)
            if t is None:
                t = MultiLagERA5Dataset._load_time_from_file(path)
            self._time_to_path[t] = path

    def _build_samples(self) -> None:
        times = sorted(self._time_to_path.keys())
        for t0 in times:
            lag6 = t0 - timedelta(hours=self.lag_hours[0])
            lag12 = t0 - timedelta(hours=self.lag_hours[1])
            lag24 = t0 - timedelta(hours=self.lag_hours[2])
            futures = tuple(
                t0 + timedelta(hours=self.rollout_step_hours * i)
                for i in range(1, self.rollout_steps + 1)
            )
            if (
                lag6 in self._time_to_path
                and lag12 in self._time_to_path
                and lag24 in self._time_to_path
                and all(t in self._time_to_path for t in futures)
            ):
                self._samples.append(
                    RolloutSamplePaths(
                        t0=self._time_to_path[t0],
                        lag6=self._time_to_path[lag6],
                        lag12=self._time_to_path[lag12],
                        lag24=self._time_to_path[lag24],
                        t_future=tuple(self._time_to_path[t] for t in futures),
                    )
                )

    def __len__(self) -> int:  # type: ignore[override]
        return len(self._samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        sample = self._samples[idx]

        x6, _y6 = MultiLagERA5Dataset._load_inputs_targets(sample.lag6)
        x12, _y12 = MultiLagERA5Dataset._load_inputs_targets(sample.lag12)
        x24, _y24 = MultiLagERA5Dataset._load_inputs_targets(sample.lag24)
        _x0, y0 = MultiLagERA5Dataset._load_inputs_targets(sample.t0)

        x6 = MultiLagERA5Dataset._normalize(x6, self.input_norm)
        x12 = MultiLagERA5Dataset._normalize(x12, self.input_norm)
        x24 = MultiLagERA5Dataset._normalize(x24, self.input_norm)
        y0 = MultiLagERA5Dataset._normalize(y0, self.target_norm)

        y_seq = [y0]
        for p in sample.t_future:
            _x, y = MultiLagERA5Dataset._load_inputs_targets(p)
            y = MultiLagERA5Dataset._normalize(y, self.target_norm)
            y_seq.append(y)

        x_in_lags = np.stack([x6, x12, x24], axis=0)  # (3, H, W, 3)
        y_seq = np.stack(y_seq, axis=0)  # (K+1, H, W, 2)

        x_in_lags_t = torch.tensor(x_in_lags, dtype=torch.float32)
        y_seq_t = torch.tensor(y_seq, dtype=torch.float32)
        return x_in_lags_t, y_seq_t
