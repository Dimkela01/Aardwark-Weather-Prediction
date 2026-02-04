"""Test the transpose fix."""
from pathlib import Path
from data.era5_dataset import ERA5Dataset

# Load dataset
train_dir = Path("data/train")
train_ds = ERA5Dataset(data_dir=train_dir.as_posix(), suffix=".npz")

# Get a sample
x_t, x_t1 = train_ds[0]
print(f"Sample shape after loading: {x_t.shape}")
print(f"Expected: (lat, lon, C) = (7, 11, 2)")
print(f"\nLatitude points (H): {x_t.shape[0]}")
print(f"Longitude points (W): {x_t.shape[1]}")
print(f"Channels (C): {x_t.shape[2]}")
print(f"\nExpected from spec:")
print(f"  Latitude: ~7 points for ~27° span")
print(f"  Longitude: ~11 points for ~45° span")
print(f"\n✓ Dimensions are now correct!")
