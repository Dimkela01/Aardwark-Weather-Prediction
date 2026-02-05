# COMPLETE PROCESSOR PRETRAINING PLAN (GLOBAL GRID)

## 1. DATA OVERVIEW
================================================================================

### Data Source
- **Train**: data/train_global/ → 5,844 files (2014-2017)
- **Val**: data/val_global/ → 1,460 files (2018)
- **Test**: data/test_global/ → 1,460 files (2019)
- **Total**: 8,764 files

### Data Structure
Each .npz file contains:
  - `inputs`: (80, 40, 3) → lon × lat × 3 channels
  - `targets`: (80, 40, 2) → lon × lat × 2 channels (Z500, T850)
  - `lat`: (40,) → latitude coordinates
  - `lon`: (80,) → longitude coordinates
  - `time`: timestamp

### Spatial Grid After Transpose
  - Height (lat): 40
  - Width (lon): 80
  - **Total**: 3,200 grid cells

### Variables & Channels
  - **Input channels (3)**: Appears to include an additional variable (precipitation? surface pressure?)
  - **Output channels (2)**: Z500 (500hPa geopotential), T850 (850hPa temperature)
  - **Processor learns**: Extract Z500, T850 from inputs and predict next timestep

## 2. TASK DEFINITION
================================================================================

### What the Processor Learns
Autoregressive atmospheric dynamics:
  - Input: x_t shape (B, 40, 80, 2) [Z500, T850 at time t]
  - Output: x̂_{t+1} shape (B, 40, 80, 2) [Z500, T850 at time t+6h]

### Training Objectives
1. **Primary**: 1-step prediction (6-hour ahead)
   - Loss: MSE between predicted x_{t+1} and actual x_{t+1}
   - Input: Current state (t)
   - Target: Next state (t+6h)

2. **Optional Secondary**: Multi-step rollout
   - Could train on K-step rollouts for "one day ahead" (4 steps = 24h)
   - But start with 1-step as it's simpler and foundational

## 3. TRAINING DATA SETUP
================================================================================

### Data Format Specification
Each timestep file contains one state pair implicitly:
  - File timestamp T: This is x_t
  - File timestamp T+6h: This is x_{t+1}

### Consecutive Pairs
With 5,844 train files with 6-hour intervals:
  - Train pairs: 5,844 - 1 = 5,843 pairs ✓
  - Val pairs: 1,460 - 1 = 1,459 pairs ✓
  - Test pairs: 1,460 - 1 = 1,459 pairs ✓

### Data Loading Procedure
```
For each directory (train_global, val_global, test_global):
  1. List all .npz files
  2. Sort chronologically
  3. For each pair (file[i], file[i+1]):
     - Load file[i]['targets'] as x_t (only Z500, T850 = 2 channels)
     - Load file[i+1]['targets'] as x_{t+1}
     - Apply normalization (mean/std)
     - Return (x_t, x_{t+1})
```

## 4. BATCH DIMENSIONS
================================================================================

### Input Batch
- **Shape**: (B, H, W, C) = (B, 40, 80, 2)
- **B (batch size)**: 32 or 64 (adjust based on GPU memory)
- **H (height/latitude)**: 40 cells
- **W (width/longitude)**: 80 cells
- **C (channels)**: 2 (Z500, T850)

### Output Batch (Prediction)
- **Shape**: (B, H, W, C) = (B, 40, 80, 2)
- Same shape as input (same channels predicted)

### Typical Batch Size Options
```
GPU Memory | Recommended Batch Size | Tokens | Memory Usage
-----------+----------------------+--------+-------------
8 GB       | 32-64                | 3200   | ~4-6 GB
16 GB      | 64-128               | 3200   | ~6-10 GB
24 GB      | 128-256              | 3200   | ~10-16 GB
```

## 5. NORMALIZATION
================================================================================

### Normalization Statistics
Use: data/processor_normalization_stats.npz
- Contains: mean, std for the 2 output channels
- Variables: Z500, T850

### Normalization Function
```python
def normalize(x, stats):
    return (x - stats.mean) / stats.std

def denormalize(x, stats):
    return x * stats.std + stats.mean
```

### Application
- Normalize inputs and targets during data loading
- Train on normalized data
- Optional: Denormalize for evaluation/logging

## 6. MODEL ARCHITECTURE
================================================================================

### ViT Processor Config (Global)
```python
ViTProcessorConfig(
    grid_size=(40, 80),           # Global grid size
    in_channels=2,                 # Z500, T850
    out_channels=2,                # Z500, T850
    embed_dim=256,                 # Token embedding dimension
    depth=6,                        # 6 transformer blocks
    num_heads=4,                    # 4 attention heads
    mlp_ratio=4,                    # Hidden dim = 256*4 = 1024
    dropout=0.0,                    # No dropout (training data sufficient)
)
```

### Model Capacity
- **Total tokens**: 40 × 80 = 3,200
- **Token embedding**: 3,200 × 256 = 819K parameters
- **Positional embeddings**: 3,200 × 256 = 819K parameters
- **Transformer blocks**: ~2.5M parameters per block × 6 = 15M
- **Output projection**: 256 × 2 = 512 parameters
- **Total**: ~17M parameters ✓

## 7. TRAINING CONFIGURATION
================================================================================

### Hyperparameters
```
Epochs: 50-100
Batch Size: 64 (adjust based on GPU)
Learning Rate: 3e-4 (default AdamW)
Warmup: 1000 steps (optional)
LR Scheduler: ReduceLROnPlateau (patience=5, factor=0.5)
Gradient Clipping: 1.0 (optional)
Weight Decay: 1e-5
```

### Training Loop Structure
```
For each epoch:
  1. Shuffle training data
  2. For each batch (x_t, x_{t+1}):
     - Forward: x_pred = model(x_t)
     - Loss: MSE(x_pred, x_{t+1})
     - Backward: loss.backward()
     - Update: optimizer.step()
     - Log: loss, RMSE every N batches
  
  3. Validation:
     - Evaluate on val set (no gradient)
     - Compute val loss, val RMSE
     - Early stopping if no improvement for 10 epochs
  
  4. Checkpointing:
     - Save best model (lowest val loss)
     - Save epoch checkpoints every N epochs
```

### Loss Function
- **Primary**: Mean Squared Error (MSE)
- **Evaluation Metric**: RMSE (Root Mean Squared Error)
- **Optional**: Spectral loss (for more realistic outputs)

## 8. EVALUATION PROTOCOL
================================================================================

### Validation Metrics
1. **MSE Loss**: Direct model optimization target
2. **RMSE**: Physical interpretation (units of K for T, m for Z500)
3. **Spatial Correlation**: How well spatial patterns are preserved
4. **Spectral Power**: Compare power spectrum of predictions vs ground truth

### Test Set Evaluation
After training completes:
  1. Evaluate on test_global
  2. Compute test loss, test RMSE
  3. Analyze prediction quality per region/variable
  4. Save metrics to CSV

## 9. EXPECTED OUTCOMES
================================================================================

### Baseline Performance
For untrained model:
  - RMSE ≈ std(targets) ≈ 50-100 (depends on normalization)

### Target Performance (After Training)
  - RMSE ≈ 0.01-0.05 (normalized units)
  - At 6-hour prediction (short-term, should be accurate)

### Convergence Timeline
- **First 5 epochs**: Rapid loss decrease (untrained baseline)
- **Epochs 5-20**: Slower improvement, model learning basic patterns
- **Epochs 20+**: Fine-tuning, diminishing returns
- **Typical**: Converge in 30-50 epochs with early stopping

## 10. OUTPUT & CHECKPOINTS
================================================================================

### Directory Structure
```
runs/processor/
├── checkpoints/
│   ├── epoch_001.pt
│   ├── epoch_002.pt
│   ├── ...
│   ├── epoch_050.pt
│   └── best.pt              ← Best validation model
├── train_log.csv            ← Per-epoch metrics
└── config.json              ← Training configuration
```

### Checkpoint Contents
```python
{
    'epoch': int,
    'model_state': model.state_dict(),
    'optimizer_state': optimizer.state_dict(),
    'loss': float (best val loss),
    'config': training args,
}
```

### Training Log (CSV)
```
epoch,train_loss,val_loss,train_rmse,val_rmse
1,0.456789,0.412345,0.675483,0.642123
2,0.234567,0.198765,0.484123,0.445678
...
50,0.012345,0.015678,0.111111,0.125234
```

## 11. IMPLEMENTATION NOTES
================================================================================

### Key Design Decisions
1. **Extract 2 channels from inputs**: 
   - The input has 3 channels, but we only use the first 2 (Z500, T850)
   - Targets already have 2 channels, so load those directly

2. **Use existing normalization stats**:
   - Already computed: data/processor_normalization_stats.npz
   - No need to recompute

3. **Sequential file ordering**:
   - Files must be chronologically ordered
   - 6-hour temporal resolution maintained
   - No gaps expected in global data

4. **Global coordinates**:
   - Global coverage: lon [-180, 180], lat [-90, 90]
   - Consistent across all splits

### Potential Issues & Solutions

| Issue | Solution |
|-------|----------|
| GPU memory overflow | Reduce batch size (32, 16) or use gradient checkpointing |
| Overfitting | Add dropout (0.1-0.2) or use early stopping |
| Slow training | Use mixed precision (torch.cuda.amp) |
| Bad predictions | Check normalization stats are correct; verify data loading |
| Model divergence | Reduce learning rate; add gradient clipping |

================================================================================

## NEXT STEPS

1. ✓ Understand data structure
2. Create custom GlobalERA5Dataset class (or adapt ERA5Dataset)
3. Create train_processor_global.py script
4. Train processor on global data
5. Evaluate on test_global
6. Compare with regional processor performance

================================================================================
