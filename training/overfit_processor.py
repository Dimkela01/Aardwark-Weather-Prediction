"""Overfit the processor on a small fixed set of samples.

Useful sanity check to ensure the processor can memorize a tiny dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch import nn

from data.era5_dataset import ERA5Dataset, NormalizationStats
from models.vit_processor import ViTProcessor, ViTProcessorConfig
from utils.spec import NUM_CHANNELS


def _compute_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred - target) ** 2)


def _compute_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return torch.sqrt(_compute_mse(pred, target)).item()


def _load_stats(path: Path) -> NormalizationStats:
    data = np.load(path)
    if "mean" not in data or "std" not in data:
        raise ValueError("Processor stats must contain mean/std")
    return NormalizationStats(mean=data["mean"], std=data["std"])


def _cache_samples(
    dataset: ERA5Dataset, indices: List[int], device: torch.device
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    cached = []
    for idx in indices:
        x_t, x_t1 = dataset[idx]
        cached.append((x_t.to(device), x_t1.to(device)))
    return cached


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--suffix", type=str, default=".npz")
    parser.add_argument("--stats-path", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache-size", type=int, default=16)
    parser.add_argument("--npz-key", type=str, default=None)
    parser.add_argument("--no-transpose", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    stats = _load_stats(args.stats_path)

    dataset = ERA5Dataset(
        data_dir=args.data_dir.as_posix(),
        suffix=args.suffix,
        normalization=stats,
        npz_key=args.npz_key,
        transpose=not args.no_transpose,
    )
    if len(dataset) < args.cache_size:
        raise ValueError("Dataset smaller than cache-size.")

    indices = np.random.choice(len(dataset), size=args.cache_size, replace=False).tolist()
    cached = _cache_samples(dataset, indices, device)

    sample_x, _ = cached[0]
    h, w, c = sample_x.shape
    if c != NUM_CHANNELS:
        raise ValueError(f"Expected {NUM_CHANNELS} channels, got {c}")

    model = ViTProcessor(
        ViTProcessorConfig(
            grid_size=(h, w),
            in_channels=NUM_CHANNELS,
            out_channels=NUM_CHANNELS,
            embed_dim=256,
            depth=6,
            num_heads=4,
        )
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for step in range(1, args.steps + 1):
        batch_idx = np.random.choice(len(cached), size=args.batch_size, replace=True)
        x_t = torch.stack([cached[i][0] for i in batch_idx], dim=0)
        x_t1 = torch.stack([cached[i][1] for i in batch_idx], dim=0)

        pred = model(x_t)
        loss = _compute_mse(pred, x_t1)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 25 == 0 or step == 1:
            rmse = _compute_rmse(pred, x_t1)
            print(f"Step {step:04d} | loss {loss.item():.6f} | rmse {rmse:.6f}")


if __name__ == "__main__":
    main()
