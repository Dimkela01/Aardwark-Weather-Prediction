#!/usr/bin/env python
"""Quick test to verify the processor training setup."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
from data.global_era5_dataset import GlobalERA5Dataset
from data.era5_dataset import NormalizationStats

print("="*70)
print("Testing GlobalERA5Dataset for 24-Hour Prediction")
print("="*70)

# Load normalization stats
print("\n1. Loading normalization stats...")
norm_stats_path = Path("data/processor_normalization_stats.npz")
norm_data = np.load(norm_stats_path)
normalization = NormalizationStats(
    mean=norm_data['mean'],
    std=norm_data['std']
)
print(f"   ✓ Mean: {normalization.mean}")
print(f"   ✓ Std:  {normalization.std}")

# Create dataset
print("\n2. Creating GlobalERA5Dataset...")
train_ds = GlobalERA5Dataset(
    data_dir="data/train_global",
    normalization=normalization,
    step_offset=4  # 24 hours
)
print(f"   ✓ Training pairs: {len(train_ds)}")

# Sample a batch
print("\n3. Sampling a training pair...")
x_t, x_t_plus_24h = train_ds[0]
print(f"   Input  (x_t):       {x_t.shape} = (lat={x_t.shape[0]}, lon={x_t.shape[1]}, channels={x_t.shape[2]})")
print(f"   Target (x_t+24h):   {x_t_plus_24h.shape}")
print(f"   Input range:  [{x_t.min():.4f}, {x_t.max():.4f}]")
print(f"   Target range: [{x_t_plus_24h.min():.4f}, {x_t_plus_24h.max():.4f}]")

# Check batch loading
print("\n4. Testing batch loading...")
from torch.utils.data import DataLoader
loader = DataLoader(train_ds, batch_size=4, shuffle=False)
batch_x, batch_y = next(iter(loader))
print(f"   Batch input shape:  {batch_x.shape}")
print(f"   Batch target shape: {batch_y.shape}")

# Test model with batch
print("\n5. Testing model with batch...")
from models.vit_processor import ViTProcessor, ViTProcessorConfig
device = torch.device("cpu")
model = ViTProcessor(
    ViTProcessorConfig(
        grid_size=(batch_x.shape[1], batch_x.shape[2]),
        in_channels=2,
        out_channels=2,
        embed_dim=256,
        depth=6,
        num_heads=4,
    )
).to(device)

batch_x = batch_x.to(device)
with torch.no_grad():
    output = model(batch_x)
print(f"   Output shape: {output.shape}")
print(f"   ✓ Model forward pass successful!")

print("\n" + "="*70)
print("✅ All tests passed! Ready to train processor")
print("="*70)

print("\nTo start training, run:")
print("  python training/train_processor.py --device cuda --epochs 100")
print("\nOr with custom parameters:")
print("  python training/train_processor.py --device cuda --epochs 200 --batch-size 32 --early-stopping-patience 20")
