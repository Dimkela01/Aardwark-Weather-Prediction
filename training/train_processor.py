"""Train the ViT processor on consecutive state pairs.

The processor learns atmospheric dynamics: x_t -> x_{t+1}
"""

from __future__ import annotations
import sys
from pathlib import Path

# Add project root to path so imports work from any directory
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data.era5_dataset import ERA5Dataset
from models.vit_processor import ViTProcessor, ViTProcessorConfig
from utils.spec import NUM_CHANNELS


def _compute_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error loss."""
    return torch.mean((pred - target) ** 2)


def _compute_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Root mean squared error metric."""
    mse = torch.mean((pred - target) ** 2)
    return torch.sqrt(mse).item()


def _evaluate_val(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate loss and RMSE on validation set."""
    model.eval()
    losses = []
    rmses = []
    with torch.no_grad():
        for x_t, x_t1 in loader:
            x_t = x_t.to(device)
            x_t1 = x_t1.to(device)
            
            # Forward pass
            x_pred = model(x_t)
            
            # Compute metrics
            loss = _compute_mse(x_pred, x_t1)
            rmse = _compute_rmse(x_pred, x_t1)
            
            losses.append(loss.item())
            rmses.append(rmse)
    
    model.train()
    return float(np.mean(losses)), float(np.mean(rmses))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ViT processor on weather dynamics")
    parser.add_argument("--train-dir", type=Path, default=Path("data/train"))
    parser.add_argument("--val-dir", type=Path, default=Path("data/val"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Load normalization statistics
    from data.era5_dataset import NormalizationStats
    norm_stats_path = Path("data/normalization_stats.npz")
    if norm_stats_path.exists():
        norm_data = np.load(norm_stats_path)
        normalization = NormalizationStats(
            mean=norm_data['mean'],
            std=norm_data['std']
        )
        print(f"Loaded normalization stats: mean={normalization.mean}, std={normalization.std}")
    else:
        print("⚠️  WARNING: normalization_stats.npz not found!")
        normalization = None

    # Load datasets
    print("\nLoading datasets...")
    train_ds = ERA5Dataset(data_dir=args.train_dir.as_posix(), suffix=".npz", normalization=normalization)
    val_ds = ERA5Dataset(data_dir=args.val_dir.as_posix(), suffix=".npz", normalization=normalization)
    test_ds = ERA5Dataset(data_dir=args.test_dir.as_posix(), suffix=".npz", normalization=normalization)

    print(f"Training set:   {len(train_ds)} pairs")
    print(f"Validation set: {len(val_ds)} pairs")
    print(f"Test set:       {len(test_ds)} pairs")

    # Create dataloaders
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    # Infer grid size from the first sample
    sample_x, _ = train_ds[0]
    h, w, c = sample_x.shape
    if c != NUM_CHANNELS:
        raise ValueError(f"Expected {NUM_CHANNELS} channels, got {c}")
    
    print(f"\nGrid size: H={h}, W={w}, C={c}")

    # Create model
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

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # Checkpoint directory
    ckpt_dir = Path("runs/processor/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print("Training Processor")
    print(f"{'='*70}\n")

    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        train_rmses = []

        for batch_idx, (x_t, x_t1) in enumerate(train_loader):
            x_t = x_t.to(device)
            x_t1 = x_t1.to(device)

            # Forward pass
            x_pred = model(x_t)

            # Loss and backward
            loss = _compute_mse(x_pred, x_t1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Metrics
            rmse = _compute_rmse(x_pred, x_t1)
            train_losses.append(loss.item())
            train_rmses.append(rmse)

            # Progress
            if (batch_idx + 1) % max(1, len(train_loader) // 5) == 0:
                print(
                    f"Epoch {epoch:3d} | Batch {batch_idx+1:3d}/{len(train_loader):3d} | "
                    f"Loss: {loss.item():.6f} | RMSE: {rmse:.6f}"
                )

        # Validation
        val_loss, val_rmse = _evaluate_val(model, val_loader, device)

        # Learning rate scheduling
        scheduler.step(val_loss)

        train_loss_mean = float(np.mean(train_losses))
        train_rmse_mean = float(np.mean(train_rmses))

        print(
            f"\nEpoch {epoch:3d} | "
            f"Train Loss: {train_loss_mean:.6f} | Train RMSE: {train_rmse_mean:.6f} | "
            f"Val Loss: {val_loss:.6f} | Val RMSE: {val_rmse:.6f}"
        )

        # Checkpointing with early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            ckpt_path = ckpt_dir / f"best_checkpoint.pt"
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
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered after {patience} epochs without improvement.")
                break

    print(f"\n{'='*70}")
    print("Training Complete")
    print(f"{'='*70}\n")

    # Evaluate on test set with best model
    print("Loading best model and evaluating on test set...")
    best_ckpt = torch.load(ckpt_dir / "best_checkpoint.pt")
    model.load_state_dict(best_ckpt["model_state"])
    
    test_loss, test_rmse = _evaluate_val(model, test_loader, device)
    print(f"Test Loss: {test_loss:.6f} | Test RMSE: {test_rmse:.6f}")

    # Save final metrics
    metrics = {
        "best_val_loss": best_val_loss,
        "test_loss": test_loss,
        "test_rmse": test_rmse,
    }
    metrics_path = ckpt_dir / "metrics.json"
    import json
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")


if __name__ == "__main__":
    main()

