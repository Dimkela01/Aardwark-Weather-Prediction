import numpy as np
import os

# Check dimensions of global data
files = sorted([f for f in os.listdir('data/val_global') if f.endswith('.npz')])[:5]

print("Checking global data dimensions:")
print("-" * 50)
for f in files:
    try:
        data = np.load(f'data/val_global/{f}')
        arr = data[data.files[0]]
        print(f"{f}: {arr.shape} (lon, lat, C)")
        if f == files[0]:
            transposed = np.transpose(arr, (1, 0, 2))
            print(f"  After transpose to (lat, lon, C): {transposed.shape}")
    except Exception as e:
        print(f"{f}: Error - {e}")

print("\n" + "-" * 50)
print("Total files in val_global:", len(files))
