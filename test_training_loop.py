# test_training_loop.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from torch.utils.data import DataLoader
import numpy as np
from data.era5_dataset import NormalizationStats
from data.global_era5_dataset import GlobalERA5Dataset

print("Loading normalization stats...")
norm_data = np.load("data/processor_normalization_stats.npz")
normalization = NormalizationStats(mean=norm_data['mean'], std=norm_data['std'])

print("Creating dataset...")
train_ds = GlobalERA5Dataset(
    data_dir="data/train_global",
    normalization=normalization,
    step_offset=4
)

print(f"Dataset length: {len(train_ds)}")

print("Creating dataloader...")
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)

print(f"DataLoader created with {len(train_loader)} batches")

print("Starting iteration...")
for i, (x, y) in enumerate(train_loader):
    print(f"Batch {i}: x.shape={x.shape}, y.shape={y.shape}")
    if i >= 2:
        break
print("Done!")
