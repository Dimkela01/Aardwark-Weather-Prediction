"""Quick overfit test for the encoder.

Goal: verify the encoder can overfit ~32 samples within a few hundred steps.
Expected shapes:
- x_t: (B, H, W, C)
- x_obs: (B, H, W, C)
- mask: (B, H, W, 1)
- encoder input: concat(x_obs, mask_float) -> (B, H, W, C+1)
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data.era5_dataset import ERA5Dataset, NormalizationStats
from data.synthetic_observations import (
    ObservationConfig,
    SyntheticObservationGenerator,
    concat_obs_and_mask,
)
from models.vit_encoder import ViTEncoder, ViTEncoderConfig
from utils.spec import NUM_CHANNELS, VARIABLES


def _masked_mse(
    pred: torch.Tensor, target: torch.Tensor, mask_f: torch.Tensor
) -> torch.Tensor:
    eps = 1e-8
    mse = (pred - target) ** 2
    weighted = mse * mask_f
    denom = mask_f.sum() * pred.shape[-1] + eps
    return weighted.sum() / denom


def _compute_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2)
    return torch.sqrt(mse).item()


def _load_stats(stats_path: Path) -> NormalizationStats:
    data = np.load(stats_path)
    if "mean" in data and "std" in data:
        mean = data["mean"]
        std = data["std"]
    else:
        mean = data[data.files[0]]
        std = data[data.files[1]]
    return NormalizationStats(mean=mean.tolist(), std=std.tolist())


def _apply_observations(
    x_t: torch.Tensor, generator: SyntheticObservationGenerator
) -> Tuple[torch.Tensor, torch.Tensor]:
    x_obs_list = []
    mask_list = []
    for i in range(x_t.shape[0]):
        x_obs_i, mask_i = generator(x_t[i])
        x_obs_list.append(x_obs_i)
        mask_list.append(mask_i)
    return torch.stack(x_obs_list, dim=0), torch.stack(mask_list, dim=0)


def _save_debug_images(
    out_dir: Path,
    x_t: torch.Tensor,
    x_obs: torch.Tensor,
    x_hat: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    x_t_np = x_t.cpu().numpy()
    x_obs_np = x_obs.cpu().numpy()
    x_hat_np = x_hat.detach().cpu().numpy()
    mask_np = mask.cpu().numpy()[:, :, 0]

    for i, var in enumerate(VARIABLES):
        vmin = float(np.min(x_t_np[:, :, i]))
        vmax = float(np.max(x_t_np[:, :, i]))
        plt.imsave(
            out_dir / f"{var}_true.png", x_t_np[:, :, i], cmap="viridis", vmin=vmin, vmax=vmax
        )
        plt.imsave(
            out_dir / f"{var}_obs.png", x_obs_np[:, :, i], cmap="viridis", vmin=vmin, vmax=vmax
        )
        plt.imsave(
            out_dir / f"{var}_recon.png", x_hat_np[:, :, i], cmap="viridis", vmin=vmin, vmax=vmax
        )
        plt.imsave(out_dir / f"{var}_mask.png", mask_np, cmap="gray")

    # Save arrays for numeric inspection.
    np.savez(
        out_dir / "debug_arrays.npz",
        x_true=x_t_np.astype(np.float32),
        x_obs=x_obs_np.astype(np.float32),
        x_recon=x_hat_np.astype(np.float32),
        mask=mask_np.astype(np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--suffix", type=str, default=".npy")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--obs-density", type=float, default=0.5)
    parser.add_argument("--block-size", type=int, nargs=2, default=(8, 8))
    parser.add_argument("--p-block", type=float, default=0.5)
    parser.add_argument("--cache-size", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/encoder/overfit_debug"))
    parser.add_argument("--stats-path", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)

    normalization = None
    if args.stats_path is not None:
        normalization = _load_stats(args.stats_path)
        print(f"Loaded normalization stats from {args.stats_path}")

    dataset = ERA5Dataset(
        data_dir=args.data_dir.as_posix(),
        suffix=args.suffix,
        normalization=normalization,
    )
    cache_size = min(args.cache_size, len(dataset))
    if cache_size < 2:
        raise ValueError("Need at least 2 samples for overfit cache.")
    indices = list(range(cache_size))
    subset = Subset(dataset, indices)

    sample_x, _ = subset[0]
    h, w, c = sample_x.shape
    if c != NUM_CHANNELS:
        raise ValueError(f"Expected {NUM_CHANNELS} channels, got {c}")

    model = ViTEncoder(
        ViTEncoderConfig(
            grid_size=(h, w),
            in_channels=NUM_CHANNELS + 1,
            out_channels=NUM_CHANNELS,
        )
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    obs_config = ObservationConfig(
        num_points=max(1, int(args.obs_density * h * w)),
        block_size=tuple(args.block_size),
        p_point=1.0,
        p_block=args.p_block,
        noise_std=0.0,
    )

    # Cache fixed observations for a true overfit test.
    generator = SyntheticObservationGenerator(obs_config)
    x_t_cache = []
    x_obs_cache = []
    mask_cache = []
    for x_t, _x_t1 in subset:
        x_obs, mask = generator(x_t)
        x_t_cache.append(x_t)
        x_obs_cache.append(x_obs)
        mask_cache.append(mask)

    x_t_cache = torch.stack(x_t_cache, dim=0)
    x_obs_cache = torch.stack(x_obs_cache, dim=0)
    mask_cache = torch.stack(mask_cache, dim=0)

    cache_loader = DataLoader(
        list(zip(x_t_cache, x_obs_cache, mask_cache)),
        batch_size=args.batch_size,
        shuffle=True,
    )

    model.train()
    data_iter = itertools.cycle(cache_loader)
    for step in range(1, args.steps + 1):
        x_t, x_obs, mask = next(data_iter)
        x_t = x_t.to(device)
        x_obs = x_obs.to(device)
        mask = mask.to(device)
        x_in = concat_obs_and_mask(x_obs, mask)

        x_hat = model(x_in)
        mask_f = mask.to(x_t.dtype)
        missing_f = 1.0 - mask_f
        mse_missing = _masked_mse(x_hat, x_t, missing_f)
        mse_observed = _masked_mse(x_hat, x_t, mask_f)
        loss = 0.9 * mse_missing + 0.1 * mse_observed

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step == 1 or step % 50 == 0 or step == args.steps:
            rmse = _compute_rmse(x_hat, x_t)
            print(f"step {step:04d} | loss {loss.item():.6f} | rmse {rmse:.6f}")

    # Save reconstructions from the last batch.
    _save_debug_images(args.out_dir, x_t[0], x_obs[0], x_hat[0], mask[0])
    print(f"Saved debug images to {args.out_dir}")


if __name__ == "__main__":
    main()
