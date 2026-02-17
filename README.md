# ML in Weather Forecast

A machine learning pipeline for medium-range weather forecasting using Vision Transformers. The system ingests sparse, noisy surface observations and produces multi-day forecasts of upper-atmosphere variables (Z500 geopotential height, T850 temperature), inspired by DeepMind's GraphCast encoder-processor architecture.

## Overview

The pipeline has two learned components:

- **Encoder**: Reconstructs complete atmospheric fields from sparse, noisy observations at a single time step. Takes masked surface variables (MSLP, T2M, TCWV) and outputs upper-air fields (Z500, T850).
- **Processor**: Advances the atmospheric state forward by 24 hours per step. Rolls out autoregressively for multi-day forecasts.

Both are Vision Transformer (ViT) models. Training proceeds in three stages: encoder pretraining, processor pretraining, then end-to-end fine-tuning.

## Dataset

ERA5 reanalysis data from WeatherBench 2, stored as 6-hourly `.npz` snapshots on an 80x40 global grid (~4.5 degree resolution).

Each file contains:
- `inputs` (80, 40, 3): MSLP, T2M, TCWV (surface observables)
- `targets` (80, 40, 2): Z500, T850 (prediction targets)
- `lat`, `lon`, `time`: metadata

Splits: train (2014-2017, 5844 files), val (2018, 1460 files), test (2019, 1460 files).

## Project Structure

```
models/
  vit_encoder.py            # ViT encoder (sparse obs -> full state)
  vit_processor.py          # ViT processor (state_t -> state_{t+1})

data/
  era5_dataset.py            # Paired dataset for processor training
  multilag_dataset.py        # Multi-lag dataset for encoder + rollout dataset
  end2end_dataset.py         # Builder for end-to-end training
  synthetic_observations.py  # Sparse masking + noise generator

training/
  train_encoder.py           # Stage 1: encoder pretraining
  train_processor.py         # Stage 2: processor pretraining
  finetune_end2end.py        # Stage 3: joint fine-tuning

scripts/
  eval_multiday_rmse.py                     # Multi-day forecast RMSE evaluation
  compute_normalization_stats.py            # Encoder stats (Europe)
  compute_normalization_stats_global.py     # Encoder stats (global)
  make_processor_stats.py                   # Processor stats from target stats
  preprocess_weatherbench2_gcs_zarr.py      # Data download (Europe)
  preprocess_weatherbench2_global_gcs_zarr.py  # Data download (global)
  plot_training_curves.py                   # Training curve visualization
  visualize_encoder_batch.py               # Encoder input/output visualization

utils/
  lag_mixer.py          # Random lag selection + one-hot encoding
  processor_bridge.py   # H,W <-> W,H transpose between encoder/processor
  spec.py               # Central constants (variables, channels, splits)
  config.py             # Project directory paths
```

## Setup

### Requirements

Python 3.10+ with a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate    # Linux/Mac
.venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

### Data Preparation

Download and preprocess global ERA5 data from WeatherBench 2:

```bash
python scripts/preprocess_weatherbench2_global_gcs_zarr.py
```

Compute normalization statistics:

```bash
python scripts/compute_normalization_stats_global.py
python scripts/make_processor_stats.py
```

## Training

### Stage 1: Encoder

```bash
python training/train_encoder.py \
  --train-dir data/train_global \
  --val-dir data/val_global \
  --stats-path data/encoder_normalization_stats_global.npz \
  --obs-density 0.4 \
  --noise-std 0.1 \
  --epochs 50 \
  --run-name encoder_global_obs04_noise01 \
  --device cuda
```

### Stage 2: Processor

```bash
python training/train_processor.py \
  --train-dir data/train_global \
  --val-dir data/val_global \
  --stats-path data/normalization_stats_global.npz \
  --npz-key targets \
  --no-transpose \
  --step-offset 4 \
  --epochs 20 \
  --run-name processor_global_trial \
  --device cuda
```

### Stage 3: End-to-End Fine-Tuning

```bash
python training/finetune_end2end.py \
  --train-dir data/train_global \
  --val-dir data/val_global \
  --encoder-ckpt runs/encoder_global_obs04_noise01/checkpoints/best.pt \
  --processor-ckpt runs/processor_global_trial/checkpoints/best_checkpoint.pt \
  --rollout-k 1 \
  --obs-density 0.4 \
  --noise-std 0.1 \
  --epochs 20 \
  --run-name finetune_global \
  --device cuda
```

## Evaluation

Multi-day ahead RMSE (1 to 7 days):

```bash
python scripts/eval_multiday_rmse.py \
  --checkpoint runs/finetune_global/checkpoints/best.pt \
  --test-dir data/test_global \
  --max-days 7 \
  --device cuda \
  --num-workers 4
```

This produces per-variable RMSE in physical units (metres for Z500, Kelvin for T850) and saves plots to `runs/finetune_global/evaluation/`.

## Model Weights

| Component         | Checkpoint                                                     |
|-------------------|----------------------------------------------------------------|
| Encoder (global)  | `runs/encoder_global_obs04_noise01/checkpoints/best.pt`        |
| Processor (global)| `runs/processor_global_trial/checkpoints/best_checkpoint.pt`   |
| Full pipeline     | `runs/finetune_global/checkpoints/best.pt`                     |

The full pipeline checkpoint contains both `encoder_state` and `processor_state`.

## Architecture Details

| Parameter       | Encoder | Processor |
|-----------------|---------|-----------|
| Grid size       | 40x80   | 80x40     |
| Patch size      | 2x2     | 1x1       |
| Embedding dim   | 192     | 256       |
| Depth           | 4       | 6         |
| Attention heads | 3       | 4         |
| Input channels  | 15      | 2         |
| Output channels | 2       | 2         |

The encoder takes 15 input channels: 3 observed values + 3 mask channels + 9 lag one-hot channels (3 variables x 3 lag times).

See [Project_report.pdf](Project_Report.pdf) for a detailed discussion of the dataset, architecture choices, training procedure, Europe vs. global comparison, and results.
