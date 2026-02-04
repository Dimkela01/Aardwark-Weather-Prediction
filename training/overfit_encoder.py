"""Quick overfit test for the encoder (multi-lag inputs).

Goal: verify the encoder can overfit a tiny cached set within a few hundred steps.
Expected shapes:
- x_in_lags: (B, 3, H, W, 3)
- y_t0: (B, H, W, 2)
- x_obs/mask: (B, H, W, 3)
- encoder input: concat(x_obs, mask_float, lag_onehot) -> (B, H, W, 15)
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

from data.multilag_dataset import MultiLagERA5Dataset
from data.era5_dataset import NormalizationStats
from data.synthetic_observations import ObservationConfig, SyntheticObservationGenerator
from models.vit_encoder import ViTEncoder, ViTEncoderConfig
from utils.lag_mixer import LagMixer
from utils.spec import VARIABLES


def _compute_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2)
    return torch.sqrt(mse).item()


def _load_stats(stats_path: Path) -> Tuple[NormalizationStats, NormalizationStats]:
    data = np.load(stats_path)
    input_stats = NormalizationStats(
        mean=data["input_mean"].tolist(), std=data["input_std"].tolist()
    )
    target_stats = NormalizationStats(
        mean=data["target_mean"].tolist(), std=data["target_std"].tolist()
    )
    return input_stats, target_stats


def _apply_observations(
    x_mixed: torch.Tensor, generator: SyntheticObservationGenerator
) -> Tuple[torch.Tensor, torch.Tensor]:
    x_obs_list = []
    mask_list = []
    for i in range(x_mixed.shape[0]):
        x_obs_i, mask_i = generator(x_mixed[i])
        x_obs_list.append(x_obs_i)
        mask_list.append(mask_i)
    return torch.stack(x_obs_list, dim=0), torch.stack(mask_list, dim=0)


def _save_debug_images(
    out_dir: Path,
    y_t0: torch.Tensor,
    x_obs: torch.Tensor,
    y_hat: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true = y_t0.cpu().numpy()
    x_obs_np = x_obs.cpu().numpy()
    y_hat_np = y_hat.detach().cpu().numpy()
    mask_np = mask.cpu().numpy()

    # Only plot targets (Z500, T850)
    for i, var in enumerate(VARIABLES[:2]):
        vmin = float(np.min(y_true[:, :, i]))
        vmax = float(np.max(y_true[:, :, i]))
        plt.imsave(
            out_dir / f"{var}_true.png", y_true[:, :, i], cmap="viridis", vmin=vmin, vmax=vmax
        )
        plt.imsave(
            out_dir / f"{var}_recon.png", y_hat_np[:, :, i], cmap="viridis", vmin=vmin, vmax=vmax
        )

    # Save obs + mask for inputs (3 channels)
    for i, name in enumerate(["mslp", "t2m", "tcwv"]):
        vmin = float(np.min(x_obs_np[:, :, i]))
        vmax = float(np.max(x_obs_np[:, :, i]))
        plt.imsave(
            out_dir / f"{name}_obs.png", x_obs_np[:, :, i], cmap="viridis", vmin=vmin, vmax=vmax
        )
        plt.imsave(out_dir / f"{name}_mask.png", mask_np[:, :, i], cmap="gray")

    np.savez(
        out_dir / "debug_arrays.npz",
        y_true=y_true.astype(np.float32),
        y_recon=y_hat_np.astype(np.float32),
        x_obs=x_obs_np.astype(np.float32),
        mask=mask_np.astype(np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--suffix", type=str, default=".npz")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--obs-density", type=float, default=0.5)
    parser.add_argument("--block-size", type=int, nargs=2, default=(8, 8))
    parser.add_argument("--p-block", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--cache-size", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/encoder_europe/overfit_debug"))
    parser.add_argument("--stats-path", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)

    input_norm = None
    target_norm = None
    if args.stats_path is not None:
        input_norm, target_norm = _load_stats(args.stats_path)
        print(f"Loaded normalization stats from {args.stats_path}")

    dataset = MultiLagERA5Dataset(
        data_dir=args.data_dir.as_posix(),
        suffix=args.suffix,
        input_norm=input_norm,
        target_norm=target_norm,
    )

    cache_size = min(args.cache_size, len(dataset))
    if cache_size < 2:
        raise ValueError("Need at least 2 samples for overfit cache.")
    indices = list(range(cache_size))
    subset = Subset(dataset, indices)

    sample_x, sample_y = subset[0]
    _, h, w, _c_in = sample_x.shape
    c_out = sample_y.shape[-1]

    model = ViTEncoder(
        ViTEncoderConfig(
            grid_size=(h, w),
            in_channels=15,
            out_channels=c_out,
            patch_size=args.patch_size,
        )
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    obs_config = ObservationConfig(
        num_points=max(1, int(args.obs_density * h * w)),
        block_size=tuple(args.block_size),
        p_point=1.0,
        p_block=args.p_block,
        noise_std=args.noise_std,
    )
    generator = SyntheticObservationGenerator(obs_config)
    lag_mixer = LagMixer(lag_count=3)

    # Cache fixed observations for a true overfit test.
    x_in_cache = []
    y_cache = []
    x_obs_cache = []
    mask_cache = []
    lag_onehot_cache = []

    fixed_lag_indices = torch.zeros((1, 3), dtype=torch.long)

    for x_in_lags, y_t0 in subset:
        x_in_lags = x_in_lags.unsqueeze(0)
        x_mixed, lag_onehot, _ = lag_mixer(x_in_lags, lag_indices=fixed_lag_indices)
        x_mixed = x_mixed.squeeze(0)
        lag_onehot = lag_onehot.squeeze(0)

        x_obs, mask = generator(x_mixed)

        x_in_cache.append(torch.cat([x_obs, mask.to(x_obs.dtype), lag_onehot], dim=-1))
        y_cache.append(y_t0)
        x_obs_cache.append(x_obs)
        mask_cache.append(mask)
        lag_onehot_cache.append(lag_onehot)

    x_in_cache = torch.stack(x_in_cache, dim=0)
    y_cache = torch.stack(y_cache, dim=0)
    x_obs_cache = torch.stack(x_obs_cache, dim=0)
    mask_cache = torch.stack(mask_cache, dim=0)
    lag_onehot_cache = torch.stack(lag_onehot_cache, dim=0)

    cache_loader = DataLoader(
        list(zip(x_in_cache, y_cache, x_obs_cache, mask_cache, lag_onehot_cache)),
        batch_size=args.batch_size,
        shuffle=True,
    )

    model.train()
    data_iter = itertools.cycle(cache_loader)
    for step in range(1, args.steps + 1):
        enc_in, y_t0, _x_obs, _mask, _lag = next(data_iter)
        enc_in = enc_in.to(device)
        y_t0 = y_t0.to(device)

        y_hat = model(enc_in)
        loss = torch.mean((y_hat - y_t0) ** 2)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step == 1 or step % 50 == 0 or step == args.steps:
            rmse = _compute_rmse(y_hat, y_t0)
            print(f"step {step:04d} | loss {loss.item():.6f} | rmse {rmse:.6f}")

    # Save reconstructions from the last batch.
    _save_debug_images(args.out_dir, y_t0[0], _x_obs[0], y_hat[0], _mask[0])
    print(f"Saved debug images to {args.out_dir}")


if __name__ == "__main__":
    main()
