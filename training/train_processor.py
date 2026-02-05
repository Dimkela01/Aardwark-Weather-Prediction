"""Train the ViT processor on fixed-step ahead predictions.

The processor learns atmospheric dynamics: x_t -> x_{t+step_offset}.
The step size depends on how your files are spaced (6h, 24h, etc.).
"""

from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
from pathlib import Path
from typing import Tuple

import numpy as np
import pathlib
import torch
from torch import nn
from torch.utils.data import DataLoader

from data.era5_dataset import ERA5Dataset, NormalizationStats
from models.vit_processor import ViTProcessor, ViTProcessorConfig
from utils.spec import NUM_CHANNELS


def _compute_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred - target) ** 2)


def _compute_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return torch.sqrt(_compute_mse(pred, target)).item()


def _evaluate_val(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    losses = []
    rmses = []
    with torch.no_grad():
        for x_t, x_t1 in loader:
            x_t = x_t.to(device)
            x_t1 = x_t1.to(device)

            x_pred = model(x_t)
            loss = _compute_mse(x_pred, x_t1)
            rmse = _compute_rmse(x_pred, x_t1)

            losses.append(loss.item())
            rmses.append(rmse)

    model.train()
    return float(np.mean(losses)), float(np.mean(rmses))


@contextmanager
def _safe_torch_load():
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals([pathlib.WindowsPath, pathlib.PosixPath]):
            yield
    else:
        yield


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ViT processor on dynamics")
    parser.add_argument("--train-dir", type=Path, default=Path("data/train"))
    parser.add_argument("--val-dir", type=Path, default=Path("data/val"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--suffix", type=str, default=".npz")
    parser.add_argument(
        "--npz-key",
        type=str,
        default=None,
        help="Optional key to select from .npz (e.g., targets).",
    )
    parser.add_argument(
        "--no-transpose",
        action="store_true",
        help="Disable (lon,lat,C)->(lat,lon,C) transpose in dataset loader.",
    )
    parser.add_argument("--step-offset", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--log-every", type=int, default=0, help="Log train metrics every N batches")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stats-path",
        type=Path,
        default=Path("data/normalization_stats.npz"),
        help="Processor stats with keys mean/std.",
    )
    parser.add_argument("--run-name", type=str, default="processor_europe")
    parser.add_argument("--resume-path", type=Path, default=None)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    print(f"Using device: {device}")

    if not args.stats_path.exists():
        raise FileNotFoundError(f"Normalization stats not found at {args.stats_path}")
    norm_data = np.load(args.stats_path)
    normalization = NormalizationStats(mean=norm_data["mean"], std=norm_data["std"])
    print(f"Loaded normalization stats: mean={normalization.mean}, std={normalization.std}")

    print("\nLoading datasets...")
    train_ds = ERA5Dataset(
        data_dir=args.train_dir.as_posix(),
        suffix=args.suffix,
        normalization=normalization,
        npz_key=args.npz_key,
        transpose=not args.no_transpose,
        step_offset=args.step_offset,
    )
    val_ds = ERA5Dataset(
        data_dir=args.val_dir.as_posix(),
        suffix=args.suffix,
        normalization=normalization,
        npz_key=args.npz_key,
        transpose=not args.no_transpose,
        step_offset=args.step_offset,
    )
    test_ds = ERA5Dataset(
        data_dir=args.test_dir.as_posix(),
        suffix=args.suffix,
        normalization=normalization,
        npz_key=args.npz_key,
        transpose=not args.no_transpose,
        step_offset=args.step_offset,
    )

    print(f"Training set:   {len(train_ds)} pairs")
    print(f"Validation set: {len(val_ds)} pairs")
    print(f"Test set:       {len(test_ds)} pairs")
    print(f"Step offset:    {args.step_offset} timesteps")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    sample_x, _ = train_ds[0]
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

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    ckpt_dir = Path("runs") / args.run_name / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path("runs") / args.run_name / "train_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if not log_path.exists():
        with log_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "train_rmse", "val_loss", "val_rmse", "lr"])

    best_val_loss = float("inf")
    patience_counter = 0
    start_epoch = 1

    if args.resume_path is not None:
        if not args.resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found at {args.resume_path}")
        with _safe_torch_load():
            ckpt = torch.load(args.resume_path, map_location=device, weights_only=False)
        if "model_state" in ckpt:
            model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("val_loss", best_val_loss))
        print(f"Resumed from {args.resume_path} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_losses = []
        train_rmses = []

        for batch_idx, (x_t, x_t1) in enumerate(train_loader, start=1):
            x_t = x_t.to(device)
            x_t1 = x_t1.to(device)

            x_pred = model(x_t)
            loss = _compute_mse(x_pred, x_t1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            rmse = _compute_rmse(x_pred, x_t1)
            train_losses.append(loss.item())
            train_rmses.append(rmse)

            if args.log_every and batch_idx % args.log_every == 0:
                train_loss_mean = float(np.mean(train_losses))
                train_rmse_mean = float(np.mean(train_rmses))
                print(
                    f"Epoch {epoch:3d} | Batch {batch_idx:4d}/{len(train_loader):4d} | "
                    f"Train Loss: {train_loss_mean:.6f} | Train RMSE: {train_rmse_mean:.6f}"
                )

        val_loss, val_rmse = _evaluate_val(model, val_loader, device)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]

        train_loss_mean = float(np.mean(train_losses))
        train_rmse_mean = float(np.mean(train_rmses))

        print(
            f"Epoch {epoch:3d} | Train Loss: {train_loss_mean:.6f} | "
            f"Train RMSE: {train_rmse_mean:.6f} | Val Loss: {val_loss:.6f} | "
            f"Val RMSE: {val_rmse:.6f} | LR: {lr:.2e}"
        )

        with log_path.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    f"{train_loss_mean:.6f}",
                    f"{train_rmse_mean:.6f}",
                    f"{val_loss:.6f}",
                    f"{val_rmse:.6f}",
                    f"{lr:.2e}",
                ]
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            ckpt_path = ckpt_dir / "best_checkpoint.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "config": vars(args),
                },
                ckpt_path,
            )
            print(f"✓ Best checkpoint saved: {ckpt_path}")
        else:
            patience_counter += 1
            if patience_counter >= args.early_stopping_patience:
                print(
                    f"Early stopping after {args.early_stopping_patience} epochs without improvement."
                )
                break

    print("\nTraining complete. Evaluating best model on test set...")
    with _safe_torch_load():
        best_ckpt = torch.load(ckpt_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])

    test_loss, test_rmse = _evaluate_val(model, test_loader, device)
    print(f"Test Loss: {test_loss:.6f} | Test RMSE: {test_rmse:.6f}")

    metrics = {
        "best_val_loss": float(best_val_loss),
        "test_loss": float(test_loss),
        "test_rmse": float(test_rmse),
    }
    metrics_path = ckpt_dir / "metrics.json"
    with metrics_path.open("w") as f:
        import json

        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
