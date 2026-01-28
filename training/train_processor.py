"""Train the ViT processor on consecutive state pairs.

The processor learns atmospheric dynamics: x_t -> x_{t+1}
"""

from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from data.era5_dataset import ERA5Dataset
from utils.spec import VARIABLES


def main() -> None:
    # Define data directories
    data_root = Path("data")
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    test_dir = data_root / "test"
    
    # Load datasets
    print("Loading datasets...")
    train_ds = ERA5Dataset(data_dir=train_dir.as_posix(), suffix=".npz")
    val_ds = ERA5Dataset(data_dir=val_dir.as_posix(), suffix=".npz")
    test_ds = ERA5Dataset(data_dir=test_dir.as_posix(), suffix=".npz")
    
    # Print dataset dimensions
    print(f"\n{'='*60}")
    print("Dataset Information:")
    print(f"{'='*60}")
    print(f"Training set:   {len(train_ds)} pairs")
    print(f"Validation set: {len(val_ds)} pairs")
    print(f"Test set:       {len(test_ds)} pairs")
    
    # Get sample to check shape
    x_t, x_t1 = train_ds[0]
    h, w, c = x_t.shape
    print(f"\nSample shape: (H={h}, W={w}, C={c})")
    print(f"Variables: {VARIABLES}")
    print(f"{'='*60}\n")
    
    # Pick 2 sample pairs from training dataset
    sample_indices = [0, len(train_ds) // 2]  # First and middle sample
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Processor Training Samples: x_t → x_{t+1}", fontsize=14, fontweight='bold')
    
    for row, idx in enumerate(sample_indices):
        x_t, x_t1 = train_ds[idx]
        
        # Convert to numpy for plotting
        x_t_np = x_t.numpy()
        x_t1_np = x_t1.numpy()
        
        # Plot Z500 at time t
        im0 = axes[row, 0].imshow(x_t_np[:, :, 0], cmap='RdBu_r', aspect='auto')
        axes[row, 0].set_title(f"Sample {idx}: Z500 at t")
        axes[row, 0].set_ylabel(f"Pair {idx}")
        plt.colorbar(im0, ax=axes[row, 0])
        
        # Plot T850 at time t
        im1 = axes[row, 1].imshow(x_t_np[:, :, 1], cmap='RdYlBu_r', aspect='auto')
        axes[row, 1].set_title(f"Sample {idx}: T850 at t")
        plt.colorbar(im1, ax=axes[row, 1])
        
        # Plot Z500 at time t+1
        im2 = axes[row, 2].imshow(x_t1_np[:, :, 0], cmap='RdBu_r', aspect='auto')
        axes[row, 2].set_title(f"Sample {idx}: Z500 at t+1")
        plt.colorbar(im2, ax=axes[row, 2])
        
        # Plot T850 at time t+1
        im3 = axes[row, 3].imshow(x_t1_np[:, :, 1], cmap='RdYlBu_r', aspect='auto')
        axes[row, 3].set_title(f"Sample {idx}: T850 at t+1")
        plt.colorbar(im3, ax=axes[row, 3])
    
    plt.tight_layout()
    
    # Save figure
    output_dir = Path("runs/processor")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sample_pairs.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Sample visualization saved to: {output_path}")
    
    plt.show()


if __name__ == "__main__":
    main()
