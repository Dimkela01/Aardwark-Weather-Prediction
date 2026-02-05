import numpy as np

# Check train_global structure
print("="*60)
print("TRAIN_GLOBAL DATA STRUCTURE")
print("="*60)
data = np.load('data/train_global/20140101_0000.npz')
print("File keys:", list(data.keys()))
print("inputs shape:", data['inputs'].shape)
print("targets shape:", data['targets'].shape)
print("lat shape:", data['lat'].shape)
print("lon shape:", data['lon'].shape)
print("\nLat values (first 5):", data['lat'][:5])
print("Lon values (first 5):", data['lon'][:5])

# Check val_global structure
print("\n" + "="*60)
print("VAL_GLOBAL DATA STRUCTURE")
print("="*60)
data2 = np.load('data/val_global/20180401_0000.npz')
print("File keys:", list(data2.keys()))
if 'inputs' in data2:
    print("Has inputs/targets structure")
    print("inputs shape:", data2['inputs'].shape)
    print("targets shape:", data2['targets'].shape)
else:
    arr_key = data2.files[0]
    print(f"Single array '{arr_key}' structure")
    print(f"Shape: {data2[arr_key].shape}")

# Check test_global structure
print("\n" + "="*60)
print("TEST_GLOBAL DATA STRUCTURE")
print("="*60)
data3 = np.load('data/test_global/20190101_0000.npz')
print("File keys:", list(data3.keys()))
if 'inputs' in data3:
    print("Has inputs/targets structure")
    print("inputs shape:", data3['inputs'].shape)
    print("targets shape:", data3['targets'].shape)
else:
    arr_key = data3.files[0]
    print(f"Single array '{arr_key}' structure")
    print(f"Shape: {data3[arr_key].shape}")

# Summary
print("\n" + "="*60)
print("SUMMARY")
print("="*60)
import os
train_files = len([f for f in os.listdir('data/train_global') if f.endswith('.npz')])
val_files = len([f for f in os.listdir('data/val_global') if f.endswith('.npz')])
test_files = len([f for f in os.listdir('data/test_global') if f.endswith('.npz')])

print(f"Train: {train_files} files")
print(f"Val:   {val_files} files")
print(f"Test:  {test_files} files")
print(f"\nTotal training samples (6-hour pairs): ~{(train_files-1) + (val_files-1)} pairs")
