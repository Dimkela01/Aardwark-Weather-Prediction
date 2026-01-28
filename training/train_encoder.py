"""Train the ViT encoder on synthetic observations.

Expected shapes:
- Dataset returns x_t, x_{t+1} as (B, H, W, C)
- Synthetic observations produce x_obs (B, H, W, C) and mask (B, H, W, 1)
- Encoder input is concat(x_obs, mask_float) -> (B, H, W, C+1)
- Encoder output is x_hat -> (B, H, W, C)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data.era5_dataset import ERA5Dataset, NormalizationStats
from data.synthetic_observations import (
    ObservationConfig,
    SyntheticObservationGenerator,
    concat_obs_and_mask,
)
from models.vit_encoder import ViTEncoder, ViTEncoderConfig
from utils.spec import NUM_CHANNELS


def _masked_mse(
    pred: torch.Tensor, target: torch.Tensor, mask_f: torch.Tensor
) -> torch.Tensor:
    """Mean squared error over masked elements.

    Args:
        pred, target: (B, H, W, C)
        mask_f: (B, H, W, 1) float mask with 1=include
    """
    eps = 1e-8
    mse = (pred - target) ** 2
    weighted = mse * mask_f
    denom = mask_f.sum() * pred.shape[-1] + eps
    return weighted.sum() / denom


def _compute_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2)
    return torch.sqrt(mse).item()


def _make_obs_config(
    density: float,
    grid_size: Tuple[int, int],
    block_size: Tuple[int, int],
    p_block: float,
    noise_std: float,
) -> ObservationConfig:
    h, w = grid_size
    num_points = max(1, int(density * h * w))
    return ObservationConfig(
        num_points=num_points,
        block_size=block_size,
        p_point=1.0,
        p_block=p_block,
        noise_std=noise_std,
    )


def _expected_eff_density(
    density: float, grid_size: Tuple[int, int], block_size: Tuple[int, int], p_block: float
) -> float:
    h, w = grid_size
    block_h = min(block_size[0], h)
    block_w = min(block_size[1], w)
    block_frac = (block_h * block_w) / float(h * w)
    # Block is applied after point sampling, so expected effective density is reduced.
    return max(0.0, density * (1.0 - p_block * block_frac))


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
    """Apply synthetic observations to a batch.

    Args:
        x_t: (B, H, W, C)
        generator: SyntheticObservationGenerator to reuse across batches.
    Returns:
        x_obs: (B, H, W, C)
        mask: (B, H, W, 1)
    """
    x_obs_list = []
    mask_list = []
    for i in range(x_t.shape[0]):
        x_obs_i, mask_i = generator(x_t[i])
        x_obs_list.append(x_obs_i)
        mask_list.append(mask_i)
    return torch.stack(x_obs_list, dim=0), torch.stack(mask_list, dim=0)


def _evaluate_val(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    generator: SyntheticObservationGenerator,
) -> Tuple[float, float, float]:
    """Evaluate loss, RMSE, and effective density on validation set."""
    model.eval()
    losses = []
    rmses = []
    densities = []
    with torch.no_grad():
        for x_t, _x_t1 in loader:
            x_t = x_t.to(device)
            x_obs, mask = _apply_observations(x_t, generator)
            x_in = concat_obs_and_mask(x_obs, mask)
            x_hat = model(x_in)

            mask_f = mask.to(x_t.dtype)
            missing_f = 1.0 - mask_f
            mse_missing = _masked_mse(x_hat, x_t, missing_f)
            mse_observed = _masked_mse(x_hat, x_t, mask_f)
            loss = 0.9 * mse_missing + 0.1 * mse_observed

            losses.append(loss.item())
            rmses.append(_compute_rmse(x_hat, x_t))
            densities.append(mask_f.mean().item())
    model.train()
    return float(np.mean(losses)), float(np.mean(rmses)), float(np.mean(densities))


def eval_rmse_by_density(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    densities: Dict[str, float],
    grid_size: Tuple[int, int],
    block_size: Tuple[int, int],
    p_block: float,
    noise_std: float,
) -> Dict[str, Tuple[float, float]]:
    """Compute RMSE for Dense/Medium/Sparse regimes on the val set."""
    results: Dict[str, Tuple[float, float]] = {}
    model.eval()
    with torch.no_grad():
        for name, density in densities.items():
            rmses = []
            eff_densities = []
            config = _make_obs_config(
                density=density,
                grid_size=grid_size,
                block_size=block_size,
                p_block=p_block,
                noise_std=noise_std,
            )
            generator = SyntheticObservationGenerator(config)
            for x_t, _x_t1 in loader:
                x_t = x_t.to(device)
                x_obs, mask = _apply_observations(x_t, generator)
                x_in = concat_obs_and_mask(x_obs, mask)
                x_hat = model(x_in)
                rmses.append(_compute_rmse(x_hat, x_t))
                eff_densities.append(mask.to(x_t.dtype).mean().item())
            results[name] = (float(np.mean(rmses)), float(np.mean(eff_densities)))
    model.train()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--suffix", type=str, default=".npy")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--obs-density", type=float, default=0.5)
    parser.add_argument("--block-size", type=int, nargs=2, default=(8, 8))
    parser.add_argument("--p-block", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.2)
    parser.add_argument("--stats-path", type=Path, default=None)
    parser.add_argument(
        "--eval-densities",
        type=str,
        default=None,
        help="Comma-separated densities for dense,medium,sparse (e.g. 0.2,0.05,0.01). "
        "If omitted, dense defaults to --obs-density and medium/sparse scale from it.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)

    normalization = None
    if args.stats_path is not None:
        normalization = _load_stats(args.stats_path)
        print(f"Loaded normalization stats from {args.stats_path}")

    train_ds = ERA5Dataset(
        data_dir=args.train_dir.as_posix(),
        suffix=args.suffix,
        normalization=normalization,
    )
    val_ds = ERA5Dataset(
        data_dir=args.val_dir.as_posix(),
        suffix=args.suffix,
        normalization=normalization,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    # Infer grid size from the first sample.
    sample_x, _ = train_ds[0]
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

    run_dir = Path("runs/encoder/checkpoints")
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path("runs/encoder/train_log.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if not log_path.exists():
        with log_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "epoch",
                    "train_loss",
                    "train_rmse",
                    "train_eff_density",
                    "val_loss",
                    "val_rmse",
                    "val_eff_density",
                ]
            )

    best_val_rmse = float("inf")

    expected_train_eff = _expected_eff_density(
        args.obs_density, (h, w), tuple(args.block_size), args.p_block
    )
    print(
        f"Expected effective density (train): {expected_train_eff:.4f} "
        f"(target {args.obs_density:.4f})"
    )

    train_config = _make_obs_config(
        density=args.obs_density,
        grid_size=(h, w),
        block_size=tuple(args.block_size),
        p_block=args.p_block,
        noise_std=args.noise_std,
    )
    train_generator = SyntheticObservationGenerator(train_config)

    val_config = _make_obs_config(
        density=args.obs_density,
        grid_size=(h, w),
        block_size=tuple(args.block_size),
        p_block=args.p_block,
        noise_std=args.noise_std,
    )
    val_generator = SyntheticObservationGenerator(val_config)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        rmses = []
        densities = []

        for x_t, _x_t1 in train_loader:
            x_t = x_t.to(device)
            x_obs, mask = _apply_observations(x_t, train_generator)
            x_in = concat_obs_and_mask(x_obs, mask)

            x_hat = model(x_in)
            mask_f = mask.to(x_t.dtype)
            densities.append(mask_f.mean().item())
            missing_f = 1.0 - mask_f
            mse_missing = _masked_mse(x_hat, x_t, missing_f)
            mse_observed = _masked_mse(x_hat, x_t, mask_f)
            loss = 0.9 * mse_missing + 0.1 * mse_observed

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())
            rmses.append(_compute_rmse(x_hat, x_t))

        train_loss = float(np.mean(losses))
        train_rmse = float(np.mean(rmses))
        train_eff_density = float(np.mean(densities))

        val_loss, val_rmse, val_eff_density = _evaluate_val(
            model, val_loader, device, val_generator
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss {train_loss:.4f} | train_rmse {train_rmse:.4f} | "
            f"train_eff_density {train_eff_density:.4f} | "
            f"val_loss {val_loss:.4f} | val_rmse {val_rmse:.4f} | "
            f"val_eff_density {val_eff_density:.4f}"
        )

        with log_path.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.6f}",
                    f"{train_rmse:.6f}",
                    f"{train_eff_density:.6f}",
                    f"{val_loss:.6f}",
                    f"{val_rmse:.6f}",
                    f"{val_eff_density:.6f}",
                ]
            )

        ckpt_path = run_dir / f"epoch_{epoch:03d}.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config": vars(args),
            },
            ckpt_path,
        )

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_path = run_dir / "best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": vars(args),
                    "best_val_rmse": best_val_rmse,
                },
                best_path,
            )
            print(f"New best checkpoint saved: {best_path} (val_rmse={best_val_rmse:.4f})")

    if args.eval_densities is None:
        densities = {
            "dense": args.obs_density,
            "medium": args.obs_density * 0.25,
            "sparse": args.obs_density * 0.05,
        }
    else:
        vals = [float(v) for v in args.eval_densities.split(",")]
        if len(vals) != 3:
            raise ValueError("--eval-densities must have three comma-separated values")
        densities = {"dense": vals[0], "medium": vals[1], "sparse": vals[2]}

    rmse_by_density = eval_rmse_by_density(
        model=model,
        loader=val_loader,
        device=device,
        densities=densities,
        grid_size=(h, w),
        block_size=tuple(args.block_size),
        p_block=args.p_block,
        noise_std=args.noise_std,
    )
    for name, (rmse, eff_density) in rmse_by_density.items():
        expected_eff = _expected_eff_density(
            densities[name], (h, w), tuple(args.block_size), args.p_block
        )
        print(
            f"val_rmse_{name}: {rmse:.4f} | eff_density_{name}: {eff_density:.4f} "
            f"(expected ~{expected_eff:.4f}, target {densities[name]:.4f})"
        )


if __name__ == "__main__":
    main()
