"""Quick script to check data dimensions."""
import numpy as np
from pathlib import Path

# Load a sample file
sample_file = Path("data/test/20190101_0000.npz")
with np.load(sample_file) as data:
    x = data['x']
    lat = data['lat']
    lon = data['lon']
    
    print(f"Data shape: {x.shape}")
    print(f"Latitude: {len(lat)} points, range {lat.min():.2f}° to {lat.max():.2f}°")
    print(f"Longitude: {len(lon)} points, range {lon.min():.2f}° to {lon.max():.2f}°")
    print(f"\nLatitude span: {lat.max() - lat.min():.2f}°")
    print(f"Longitude span: {lon.max() - lon.min():.2f}°")
    print(f"\nExpected from spec: lat 35-70° (35° span), lon -10 to 40° (50° span)")
