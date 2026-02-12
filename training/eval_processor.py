"""Evaluate trained processor: print metrics and visualize predictions vs ground truth."""

from __future__ import annotations
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.era5_dataset import ERA5Dataset, NormalizationStats
from models.vit_processor import ViTProcessor
from utils.spec import NUM_CHANNELS


def _compute_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Root mean squared error metric."""
    mse = torch.mean((pred - target) ** 2)
    return torch.sqrt(mse).item()


def _compute_mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean squared error metric."""
    return torch.mean((pred - target) ** 2).item()


def _compute_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean absolute error metric."""
    return torch.mean(torch.abs(pred - target)).item()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained processor on test set")
    parser.add_argument("--test-dir", type=Path, default=Path("data/test"))
    parser.add_argument(
        "--ckpt-path",
        type=Path,
        default=Path("runs/processor/checkpoints/best_checkpoint.pt"),
    )
    parser.add_argument("--stats-path", type=Path, default=Path("data/normalization_stats.npz"))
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
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/processor/evaluations"),
        help="Directory for evaluation figures and metrics JSON.",
    )
    parser.add_argument(
        "--transpose-for-plot",
        action="store_true",
        help="Transpose (H, W) maps to (W, H) for visualization only.",
    )
    parser.add_argument("--num-samples", type=int, default=4, help="Number of samples to visualize")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Using device: {device}\n")

    # Load normalization statistics
    norm_stats_path = args.stats_path
    if norm_stats_path.exists():
        norm_data = np.load(norm_stats_path)
        normalization = NormalizationStats(
            mean=norm_data['mean'],
            std=norm_data['std']
        )
        print(f"Loaded normalization stats")
    else:
        raise FileNotFoundError(f"Normalization stats not found at {norm_stats_path}")

    # Load test dataset
    print(f"Loading test dataset from {args.test_dir}...")
    test_ds = ERA5Dataset(
        data_dir=args.test_dir.as_posix(),
        suffix=args.suffix,
        normalization=normalization,
        npz_key=args.npz_key,
        transpose=not args.no_transpose,
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    print(f"Test set size: {len(test_ds)} pairs\n")

    # Load checkpoint
    if not args.ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {args.ckpt_path}")
    
    print(f"Loading checkpoint from {args.ckpt_path}...")
    ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)
    
    # Get model config from checkpoint
    config_dict = ckpt.get("config", {})
    
    # Infer grid size from first sample
    sample_x, _ = test_ds[0]
    h, w, c = sample_x.shape
    
    # Create model and load weights
    from models.vit_processor import ViTProcessorConfig
    config = ViTProcessorConfig(
        grid_size=(h, w),
        in_channels=NUM_CHANNELS,
        out_channels=NUM_CHANNELS,
        embed_dim=256,
        depth=6,
        num_heads=4,
    )
    model = ViTProcessor(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print(f"Grid size: H={h}, W={w}, C={c}\n")

    # Evaluate on test set
    print(f"{'='*70}")
    print("TEST SET EVALUATION")
    print(f"{'='*70}\n")
    
    all_losses = []
    all_rmses = []
    all_maes = []
    all_preds = []
    all_targets = []
    all_z500_rmses = []
    all_z500_maes = []
    all_t850_rmses = []
    all_t850_maes = []
    
    with torch.no_grad():
        for batch_idx, (x_t, x_t1) in enumerate(test_loader):
            x_t = x_t.to(device)
            x_t1 = x_t1.to(device)
            
            # Forward pass
            x_pred = model(x_t)
            
            # Metrics - overall
            loss = _compute_mse(x_pred, x_t1)
            rmse = _compute_rmse(x_pred, x_t1)
            mae = _compute_mae(x_pred, x_t1)
            
            all_losses.append(loss)
            all_rmses.append(rmse)
            all_maes.append(mae)
            
            # Metrics - per variable
            z500_rmse = _compute_rmse(x_pred[:, :, :, 0], x_t1[:, :, :, 0])
            z500_mae = _compute_mae(x_pred[:, :, :, 0], x_t1[:, :, :, 0])
            t850_rmse = _compute_rmse(x_pred[:, :, :, 1], x_t1[:, :, :, 1])
            t850_mae = _compute_mae(x_pred[:, :, :, 1], x_t1[:, :, :, 1])
            
            all_z500_rmses.append(z500_rmse)
            all_z500_maes.append(z500_mae)
            all_t850_rmses.append(t850_rmse)
            all_t850_maes.append(t850_mae)
            
            # Store for visualization
            all_preds.append(x_pred.cpu().numpy())
            all_targets.append(x_t1.cpu().numpy())
    
    # Aggregate metrics
    test_loss = float(np.mean(all_losses))
    test_rmse = float(np.mean(all_rmses))
    test_mae = float(np.mean(all_maes))
    
    z500_rmse = float(np.mean(all_z500_rmses))
    z500_mae = float(np.mean(all_z500_maes))
    t850_rmse = float(np.mean(all_t850_rmses))
    t850_mae = float(np.mean(all_t850_maes))
    
    print(f"Test Loss (MSE):  {test_loss:.6f}")
    print(f"Test RMSE (overall): {test_rmse:.6f}")
    print(f"Test MAE (overall):  {test_mae:.6f}")
    print()
    
    # Per-variable metrics in normalized domain
    print("Per-variable metrics (normalized domain):")
    print(f"  Z500: RMSE={z500_rmse:.6f}, MAE={z500_mae:.6f}")
    print(f"  T850: RMSE={t850_rmse:.6f}, MAE={t850_mae:.6f}")
    print()
    
    # Convert to physical units
    print("Physical interpretation (absolute units):")
    print(f"  Z500 RMSE (1σ): ~{z500_rmse * normalization.std[0]:.1f} m")
    print(f"  Z500 MAE:       ~{z500_mae * normalization.std[0]:.1f} m")
    print(f"  T850 RMSE (1σ): ~{t850_rmse * normalization.std[1]:.2f} K")
    print(f"  T850 MAE:       ~{t850_mae * normalization.std[1]:.2f} K")
    print()

    # Visualize sample predictions
    print(f"{'='*70}")
    print(f"VISUALIZATION: Comparing {args.num_samples} test samples")
    print(f"{'='*70}\n")
    
    # Stack all predictions and targets
    all_preds = np.concatenate(all_preds, axis=0)  # (N, H, W, C)
    all_targets = np.concatenate(all_targets, axis=0)  # (N, H, W, C)
    
    num_to_plot = min(args.num_samples, len(all_preds))
    
    for sample_idx in range(num_to_plot):
        pred_norm = all_preds[sample_idx]  # (H, W, C) - normalized
        target_norm = all_targets[sample_idx]  # (H, W, C) - normalized
        
        # Denormalize to absolute values
        pred_abs = pred_norm * normalization.std + normalization.mean
        target_abs = target_norm * normalization.std + normalization.mean
        error_abs = np.abs(pred_abs - target_abs)
        
        # Create figure with subplots for each variable
        fig, axes = plt.subplots(3, 2, figsize=(12, 10))
        fig.suptitle(f"Sample {sample_idx + 1} - Predicted vs Target Grid (Absolute Values)", fontsize=14, fontweight='bold')
        
        var_names = ["Z500 (m)", "T850 (K)"]
        
        for var_idx, var_name in enumerate(var_names):
            true_map = target_abs[:, :, var_idx]
            pred_map = pred_abs[:, :, var_idx]
            if args.transpose_for_plot:
                true_map = true_map.T
                pred_map = pred_map.T

            # True
            im0 = axes[var_idx, 0].imshow(true_map, cmap='viridis')
            axes[var_idx, 0].set_title(f"{var_name} - Target (True Next State)")
            axes[var_idx, 0].set_ylabel("Latitude")
            plt.colorbar(im0, ax=axes[var_idx, 0])
            
            # Predicted
            im1 = axes[var_idx, 1].imshow(pred_map, cmap='viridis')
            axes[var_idx, 1].set_title(f"{var_name} - Predicted")
            axes[var_idx, 1].set_ylabel("Latitude")
            plt.colorbar(im1, ax=axes[var_idx, 1])
        
        # Error (absolute difference)
        for var_idx in range(2):
            err_map = error_abs[:, :, var_idx]
            if args.transpose_for_plot:
                err_map = err_map.T
            im_err = axes[2, var_idx].imshow(err_map, cmap='RdYlBu_r')
            axes[2, var_idx].set_title(f"{var_names[var_idx]} - Absolute Error")
            axes[2, var_idx].set_ylabel("Latitude")
            axes[2, var_idx].set_xlabel("Longitude")
            plt.colorbar(im_err, ax=axes[2, var_idx])
        
        plt.tight_layout()
        
        # Save figure
        output_dir = args.out_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"sample_{sample_idx:03d}_prediction.png"
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        
        plt.close()
    
    print()
    print(f"All visualizations saved to {args.out_dir}/")
    
    # Save metrics to JSON
    metrics = {
        "test_loss_mse": test_loss,
        "test_rmse_overall": test_rmse,
        "test_mae_overall": test_mae,
        "z500_rmse_normalized": z500_rmse,
        "z500_mae_normalized": z500_mae,
        "z500_rmse_physical_m": float(z500_rmse * normalization.std[0]),
        "z500_mae_physical_m": float(z500_mae * normalization.std[0]),
        "t850_rmse_normalized": t850_rmse,
        "t850_mae_normalized": t850_mae,
        "t850_rmse_physical_K": float(t850_rmse * normalization.std[1]),
        "t850_mae_physical_K": float(t850_mae * normalization.std[1]),
        "num_test_samples": len(all_preds),
        "grid_shape": [h, w, c],
    }
    
    metrics_path = args.out_dir / "test_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"✓ Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
