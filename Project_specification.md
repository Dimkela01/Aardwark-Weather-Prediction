# Project Specification  
## Simplified End-to-End Weather Forecasting (Aardvark-Inspired)

**Course:** Numerical Analysis in Machine Learning  
**Project type:** Scoped conceptual reproduction  
**Inspired by:** *End-to-end data-driven weather prediction* (Nature, 2025)

---

## 1. Project Goal

The goal of this project is to reproduce, at small scale, the **core numerical idea** of the Aardvark paper:

> Learn a sufficient atmospheric state from incomplete observations and advance this state forward in time using a learned dynamical operator.

A full replication of the paper is infeasible due to data scale, observational pipelines (e.g. satellite radiances), and computational cost. Instead, this project implements a **controlled observing system simulation experiment (OSSE)** that preserves the mathematical structure of the problem while remaining computationally feasible.

---

## 2. Conceptual Structure

The system follows a modular architecture:

1. **Encoder (state estimation / inverse problem)**  
   Maps sparse and partial observations at time `t` to a full atmospheric state.

2. **Processor (learned dynamics / time-stepping operator)**  
   Advances the state forward in time autoregressively.

3. **No explicit decoder**  
   The latent state is represented directly on the physical grid (ERA5 variables).

---

## 3. Dataset

### 3.1 Source
- **ERA5 reanalysis**, preferably in **WeatherBench-style format**.

### 3.2 Spatial domain
- **Europe regional crop**
  - Latitude: ~35°N to 70°N
  - Longitude: ~−10°E to 40°E

### 3.3 Resolution
- **5° latitude–longitude grid**

### 3.4 Temporal resolution
- **Daily snapshots (00:00 UTC)**

### 3.5 Time split
- Train: **2014–2017**
- Validation: **2018**
- Test: **2019**

### 3.6 Variables
- **Z500**: geopotential height at 500 hPa  
- **T850**: temperature at 850 hPa  

All variables are normalized using training-set statistics.

---

## 4. Synthetic Observation Model (OSSE)

Synthetic observations are generated from ERA5 truth.

Given true state `x_t`, observations are defined as:

```
y_t = H(x_t) + ε
```

### Observation patterns
- Random point sampling (in-situ–like)
- Block masking (satellite-gap–like)

### Observation densities
- Dense: ~20%
- Medium: ~5%
- Sparse: ~1%

### Noise
- Gaussian noise: `N(0, 0.05²)` (normalized units)

Encoder input:
```
concat(x_obs, mask) → H × W × 3
```

---

## 5. Model Architectures

### Encoder
- Vision Transformer
- Patch size: 1×1
- Depth: 4
- Embedding dim: 192
- Heads: 3
- Output: reconstructed state `x̂_t`

### Processor
- Vision Transformer
- Patch size: 1×1
- Depth: 6
- Embedding dim: 256
- Heads: 4
- Output: `x_{t+1}`

---

## 6. Training Procedure

1. **Processor pretraining**  
   `x_t → x_{t+1}`

2. **Encoder training**  
   `(x_obs, mask) → x_t`

3. **End-to-end fine-tuning**  
   Short rollout (K=2):
   `x̂_t → x̃_{t+1} → x̃_{t+2}`

---

## 7. Evaluation

### Baselines
- Persistence
- True-state-initialized processor

### Metrics
- RMSE

### Required analyses
1. Lead-time 0 error vs observation density  
2. RMSE vs lead time (1–10 days)  
3. Sufficiency gap: inferred-init vs true-init forecasts  

Optional:
- Spectral analysis of forecast fields

---

## 8. Limitations

This project does not attempt to:
- replicate satellite radiative transfer,
- build operational DA systems,
- match full-scale forecast skill.

It focuses on the **numerical structure of learned state estimation and dynamics**.

---

## 9. Implementation Notes

- Framework: PyTorch
- Hardware: MacBook (CPU) + Google Colab (GPU)
- Emphasis on clarity and numerical behavior
