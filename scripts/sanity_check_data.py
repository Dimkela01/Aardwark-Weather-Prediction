"""Minimal data sanity-check script.

Loads a small batch from ERA5Dataset, prints shapes/dtypes, reports observed
fraction for dense/medium/sparse settings, and saves debug PNGs.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.era5_dataset import ERA5Dataset
from data.synthetic_observations import ObservationConfig, SyntheticObservationGenerator
from utils.spec import VARIABLES


def _make_dummy_data(root: Path, shape: Tuple[int, int, int]) -> Path:
    """Create a tiny dummy dataset with three timesteps.

    This is a fallback so the script can run without real ERA5 files.
    """
    root.mkdir(parents=True, exist_ok=True)
    for t in range(3):
        arr = np.random.randn(*shape).astype(np.float32)
        np.save(root / f"sample_{t:03d}.npy", arr)
    return root


def _save_debug_images(
    out_dir: Path, x_t: torch.Tensor, x_obs: torch.Tensor, mask: torch.Tensor
) -> None:
    """Save true field, observed field, and mask PNGs per variable."""
    out_dir.mkdir(parents=True, exist_ok=True)
    x_t_np = x_t.cpu().numpy()
    x_obs_np = x_obs.cpu().numpy()
    mask_np = mask.cpu().numpy()[:, :, 0]

    for i, var in enumerate(VARIABLES):
        plt.imsave(out_dir / f"{var}_true.png", x_t_np[:, :, i], cmap="viridis")
        plt.imsave(out_dir / f"{var}_obs.png", x_obs_np[:, :, i], cmap="viridis")
        plt.imsave(out_dir / f"{var}_mask.png", mask_np, cmap="gray")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--suffix", type=str, default=".npy")
    parser.add_argument("--out-dir", type=Path, default=Path("debug_outputs"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = args.data_dir
    if data_dir is None:
        tmp_root = Path(tempfile.mkdtemp(prefix="era5_dummy_"))
        data_dir = _make_dummy_data(tmp_root, shape=(16, 24, 2))

    dataset = ERA5Dataset(data_dir=data_dir.as_posix(), suffix=args.suffix)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    x_t, x_t1 = batch

    print("x_t:", x_t.shape, x_t.dtype)
    print("x_t_plus_1:", x_t1.shape, x_t1.dtype)

    # Observed fraction for density settings using full operator config.
    densities = {"dense": 0.20, "medium": 0.05, "sparse": 0.01}
    h, w, _c = x_t[0].shape
    for name, density in densities.items():
        num_points = max(1, int(density * h * w))
        config = ObservationConfig(num_points=num_points, p_point=1.0)
        generator = SyntheticObservationGenerator(config)
        x_obs, mask = generator(x_t[0])
        observed_fraction = mask.float().mean().item()
        print(
            f"{name} target_density: {density:.4f} | "
            f"effective_density: {observed_fraction:.4f}"
        )

    # Save debug images for the first sample in the batch.
    default_config = ObservationConfig()
    generator = SyntheticObservationGenerator(default_config)
    x_obs, mask = generator(x_t[0])
    _save_debug_images(args.out_dir, x_t[0], x_obs, mask)
    print(f"Saved debug PNGs to {args.out_dir}")


if __name__ == "__main__":
    main()
