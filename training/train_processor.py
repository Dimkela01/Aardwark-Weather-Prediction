"""Train the ViT processor on 24-hour ahead predictions.

The processor learns atmospheric dynamics: x_t -> x_{t+24h}
For global data: 6-hour timesteps, so t+4 steps = t+24h
"""

from __future__ import annotations
import sys
from pathlib import Path

# Add project root to path so imports work from any directory
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
from typing import Tuple
import csv
from datetime import datetime

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data.era5_dataset import NormalizationStats
from data.global_era5_dataset import GlobalERA5Dataset
from models.vit_processor import ViTProcessor, ViTProcessorConfig
import json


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
        for x_t, x_t_plus_24h in loader:
            x_t = x_t.to(device)
            x_t_plus_24h = x_t_plus_24h.to(device)
            
            # Forward pass
            x_pred = model(x_t)
            
            # Compute metrics
            loss = _compute_mse(x_pred, x_t_plus_24h)
            rmse = _compute_rmse(x_pred, x_t_plus_24h)
            
            losses.append(loss.item())
            rmses.append(rmse)
    
    model.train()
    return float(np.mean(losses)), float(np.mean(rmses))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train ViT processor on 24-hour global weather dynamics"
    )
    parser.add_argument("--train-dir", type=Path, default=Path("data/train_global"))
    parser.add_argument("--val-dir", type=Path, default=Path("data/val_global"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/test_global"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step-offset", type=int, default=4, help="Steps ahead (4 steps = 24h)")
    parser.add_argument("--early-stopping-patience", type=int, default=15, help="Early stopping patience")
    args = parser.parse_args()

    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Check CUDA availability and set device
    if args.device == "cuda" and not torch.cuda.is_available():
        print(f"WARNING: CUDA requested but not available. Falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Load normalization statistics
    norm_stats_path = Path("data/processor_normalization_stats.npz")
    if norm_stats_path.exists():
        norm_data = np.load(norm_stats_path)
        normalization = NormalizationStats(
            mean=norm_data['mean'],
            std=norm_data['std']
        )
        print(f"[OK] Loaded processor normalization stats")
        print(f"  Mean: {normalization.mean}")
        print(f"  Std:  {normalization.std}")
    else:
        raise FileNotFoundError(f"Normalization stats not found: {norm_stats_path}")

    # Load datasets
    print("\n" + "="*70)
    print("Loading Global ERA5 Datasets (24-hour prediction)")
    print("="*70)
    train_ds = GlobalERA5Dataset(
        data_dir=args.train_dir.as_posix(),
        normalization=normalization,
        step_offset=args.step_offset
    )
    val_ds = GlobalERA5Dataset(
        data_dir=args.val_dir.as_posix(),
        normalization=normalization,
        step_offset=args.step_offset
    )
    test_ds = GlobalERA5Dataset(
        data_dir=args.test_dir.as_posix(),
        normalization=normalization,
        step_offset=args.step_offset
    )

    print(f"\n[Dataset Statistics]")
    print(f"   Training pairs:   {len(train_ds)}")
    print(f"   Validation pairs: {len(val_ds)}")
    print(f"   Test pairs:       {len(test_ds)}")
    print(f"   Prediction horizon: {args.step_offset} steps = {args.step_offset * 6}h")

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
    sample_x, sample_y = train_ds[0]
    h, w, c = sample_x.shape
    h_y, w_y, c_y = sample_y.shape
    
    if c != 2 or c_y != 2:
        raise ValueError(f"Expected 2 channels, got input: {c}, target: {c_y}")
    if (h, w) != (h_y, w_y):
        raise ValueError(f"Shape mismatch: input {(h,w)} vs target {(h_y,w_y)}")
    
    print(f"\n[Grid Configuration]")
    print(f"   Input shape:  {h} × {w} × {c} (lat × lon × channels)")
    print(f"   Output shape: {h_y} × {w_y} × {c_y} (lat × lon × channels)")
    print(f"   Variables: Z500, T850")

    # Create model
    model = ViTProcessor(
        ViTProcessorConfig(
            grid_size=(h, w),
            in_channels=2,
            out_channels=2,
            embed_dim=256,
            depth=6,
            num_heads=4,
        )
    ).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[Model Statistics]")
    print(f"   Total parameters:     {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # Checkpoint directory
    ckpt_dir = Path("runs/processor/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path("runs/processor")
    log_dir.mkdir(parents=True, exist_ok=True)

    # Training log CSV
    log_path = log_dir / "train_log.csv"
    log_file = open(log_path, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow(["epoch", "train_loss", "val_loss", "train_rmse", "val_rmse", "lr"])

    print(f"\n{'='*70}")
    print("[Training Processor on Global 24-Hour Prediction]")
    print(f"{'='*70}")
    print(f"Epochs: {args.epochs} | Batch Size: {args.batch_size} | LR: {args.lr}")
    print(f"Early Stopping Patience: {args.early_stopping_patience}")
    print(f"{'='*70}\n")

    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        train_rmses = []

        for batch_idx, (x_t, x_t_plus_24h) in enumerate(train_loader):
            x_t = x_t.to(device)
            x_t_plus_24h = x_t_plus_24h.to(device)

            # Forward pass
            x_pred = model(x_t)

            # Loss and backward
            loss = _compute_mse(x_pred, x_t_plus_24h)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Metrics
            rmse = _compute_rmse(x_pred, x_t_plus_24h)
            train_losses.append(loss.item())
            train_rmses.append(rmse)

            # Progress with validation every 18 batches
            if (batch_idx + 1) % 18 == 0 or (batch_idx + 1) == len(train_loader):
                # Compute intermediate train metrics
                train_loss_so_far = float(np.mean(train_losses))
                train_rmse_so_far = float(np.mean(train_rmses))
                
                # Compute validation metrics
                val_loss, val_rmse = _evaluate_val(model, val_loader, device)
                
                # Switch back to training mode
                model.train()
                
                print(
                    f"Epoch {epoch:3d} | Batch {batch_idx+1:3d}/{len(train_loader):3d} | "
                    f"Train Loss: {train_loss_so_far:.6f} | Train RMSE: {train_rmse_so_far:.6f} | "
                    f"Val Loss: {val_loss:.6f} | Val RMSE: {val_rmse:.6f}"
                )

        # Validation
        val_loss, val_rmse = _evaluate_val(model, val_loader, device)

        # Learning rate scheduling
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        train_loss_mean = float(np.mean(train_losses))
        train_rmse_mean = float(np.mean(train_rmses))

        # Log metrics
        log_writer.writerow([
            epoch,
            f"{train_loss_mean:.6f}",
            f"{val_loss:.6f}",
            f"{train_rmse_mean:.6f}",
            f"{val_rmse:.6f}",
            f"{current_lr:.2e}"
        ])
        log_file.flush()

        # Print progress
        print(
            f"Epoch {epoch:3d}/{args.epochs:3d} | "
            f"Loss: {train_loss_mean:.6f} → {val_loss:.6f} | "
            f"RMSE: {train_rmse_mean:.6f} → {val_rmse:.6f} | "
            f"LR: {current_lr:.2e}"
        )

        # Checkpointing with early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            ckpt_path = ckpt_dir / "best.pt"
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
            print(f"   [SAVED] Best model saved (val_loss: {val_loss:.6f})")
        else:
            patience_counter += 1
            print(f"   [WARNING] No improvement ({patience_counter}/{args.early_stopping_patience})")
            if patience_counter >= args.early_stopping_patience:
                print(f"\n[EARLY STOPPING] Triggered after {args.early_stopping_patience} epochs without improvement.")
                break

    log_file.close()

    print(f"\n{'='*70}")
    print("[Training Complete]")
    print(f"{'='*70}\n")

    # Evaluate on test set with best model
    print("[Evaluating best model on test set...]")
    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model_state"])
    
    test_loss, test_rmse = _evaluate_val(model, test_loader, device)
    print(f"Test Loss: {test_loss:.6f} | Test RMSE: {test_rmse:.6f}")

    # Save final metrics
    metrics = {
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "test_loss": float(test_loss),
        "test_rmse": float(test_rmse),
        "total_epochs_trained": epoch,
        "timestamp": datetime.now().isoformat(),
    }
    metrics_path = log_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n[OK] Metrics saved to {metrics_path}")
    print(f"[OK] Training log saved to {log_path}")
    print(f"[OK] Best model saved to {ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

