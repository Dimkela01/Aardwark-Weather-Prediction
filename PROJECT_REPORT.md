# ML in Weather Forecast — Project Report

## 1. Introduction

This project builds an end-to-end machine learning pipeline for medium-range weather forecasting, inspired by the encoder–processor design of DeepMind's GraphCast. The system ingests sparse, noisy weather observations and produces multi-day forecasts of upper-atmosphere variables — specifically geopotential height at 500 hPa (Z500) and temperature at 850 hPa (T850). These are standard benchmark variables in numerical weather prediction (NWP) because they reflect the large-scale dynamics of the atmosphere: Z500 captures the shape and movement of planetary waves and cyclones, while T850 is a good proxy for surface temperature patterns.

The pipeline consists of two learned components. An **encoder** reconstructs a complete atmospheric state from partial observations at a single moment in time. A **processor** then advances that state forward in time, one day per step, to generate multi-day forecasts. Both are based on the Vision Transformer (ViT) architecture.

---

## 2. Dataset

### 2.1 Source

The data comes from **ERA5** (the fifth-generation ECMWF reanalysis), accessed through the WeatherBench 2 Zarr archive on Google Cloud Storage. ERA5 provides a physically consistent, hourly, global atmospheric reconstruction on a 0.25° latitude–longitude grid. It is widely considered the closest-to-truth reference for atmospheric state estimation and is the standard training target for learned weather models (Pangu-Weather, GraphCast, FourCastNet, etc.).

### 2.2 Variables

Each 6-hourly snapshot is stored as an `.npz` file containing:

| Array     | Shape       | Variables                                       | Role         |
|-----------|-------------|--------------------------------------------------|--------------|
| `inputs`  | (80, 40, 3) | Mean sea-level pressure (MSLP), 2m temperature (T2M), total column water vapour (TCWV) | Encoder input (observable variables)  |
| `targets` | (80, 40, 2) | Geopotential at 500 hPa (Z500), temperature at 850 hPa (T850) | Prediction target  |
| `lat`     | (40,)       | Latitude coordinates                              | Metadata     |
| `lon`     | (80,)       | Longitude coordinates                             | Metadata     |
| `time`    | scalar      | ISO timestamp                                     | Metadata     |

The on-disk arrays are stored in `(lon, lat, C)` order and are transposed to `(lat, lon, C)` = `(H, W, C)` at load time, giving a spatial grid of **H=40, W=80** (approximately 4.5° resolution).

The choice of input variables (MSLP, T2M, TCWV) is deliberate. These are quantities that real-world weather stations and satellites can directly measure at the surface or from space. The target variables (Z500, T850) are upper-atmosphere quantities that cannot be directly observed everywhere — they are precisely the kind of fields that reanalysis and NWP models aim to reconstruct. This mimics the real forecasting problem: infer the 3D atmospheric state from sparse surface and satellite observations, then evolve it forward.

### 2.3 Temporal resolution and splits

Data is sampled every **6 hours** (00:00, 06:00, 12:00, 18:00 UTC), giving 4 snapshots per day. The year-based splits are:

| Split       | Years       | Files (global) | Files (Europe) |
|-------------|-------------|----------------|----------------|
| Training    | 2014–2017   | 5,844          | 3,290          |
| Validation  | 2018        | 1,460          | 1,095          |
| Test        | 2019        | 1,460          | 1,095          |

### 2.4 Two grid configurations

The project was developed in two stages with different spatial coverage:

- **Europe crop**: A regional subset covering roughly 30°N–60°N, 10°W–30°E. This was the initial training domain.
- **Global grid**: The full 80×40 grid covering the entire globe at ~4.5° spacing. This became the primary configuration after observing limitations of the regional approach (see Section 7).

### 2.5 Normalization

All inputs and targets are z-score normalized (subtract mean, divide by standard deviation) computed over the training set. Two separate sets of statistics are maintained:

- **Encoder stats**: Per-variable mean/std for the 3 input variables and the 2 target variables, computed from the training split. Stored as `input_mean`, `input_std`, `target_mean`, `target_std`.
- **Processor stats**: Per-variable mean/std for the 2 target variables only (Z500, T850), stored as `mean`, `std`. These happen to be numerically identical to the encoder target stats, since both are computed from the same Z500/T850 fields over the training period.

---

## 3. Architecture

### 3.1 Why Vision Transformers?

The atmospheric state at each grid point depends on conditions potentially far away — a forming cyclone in the Atlantic affects weather over Europe days later. Convolutional neural networks (CNNs) are effective at capturing local spatial patterns, but they need many layers to propagate information across long distances, since each convolutional layer only "sees" a small neighbourhood. Transformers, by contrast, use self-attention: every position in the grid can attend to every other position in a single layer. This makes them naturally suited to atmospheric dynamics, where long-range teleconnections (e.g. the jet stream, Rossby waves) are physically fundamental.

The ViT (Vision Transformer) architecture treats a 2D spatial grid like a sequence of visual tokens:
1. Divide the grid into non-overlapping patches.
2. Project each patch into a fixed-dimensional embedding.
3. Add learnable positional embeddings so the model knows where each patch is.
4. Process the token sequence through Transformer encoder layers (self-attention + MLP).
5. Project the outputs back to the spatial grid.

This is analogous to how weather models work: represent the atmosphere on a grid, then apply learned dynamics. The key advantage over traditional NWP is that the model learns the dynamics directly from data, rather than solving discretized partial differential equations.

### 3.2 Encoder (ViT)

The encoder's job is to reconstruct complete atmospheric fields (Z500, T850) from sparse, noisy observations of surface variables (MSLP, T2M, TCWV).

**Architecture:**

| Parameter       | Value   |
|-----------------|---------|
| Grid size       | (40, 80) |
| Patch size      | 2×2     |
| Embedding dim   | 192     |
| Depth           | 4 layers |
| Attention heads | 3       |
| MLP ratio       | 4×      |
| Input channels  | 15      |
| Output channels | 2       |

The input has 15 channels because it is a concatenation of:
- **x_obs** (3 channels): The observed values at grid points that have observations; zero where masked.
- **mask** (3 channels): A binary mask indicating which grid points have observations (1) and which are missing (0), one channel per input variable.
- **lag_onehot** (9 channels): A one-hot encoding of the temporal lag used for each variable. Since we use 3 lag times (6h, 12h, 24h) and 3 input variables, this gives 3 × 3 = 9 channels.

The encoder uses a 2×2 patch size, meaning each token represents a 2×2 region of the grid. This reduces the token count by 4× compared to 1×1 patches, making self-attention computationally tractable while still maintaining spatial resolution for a grid of this size. With H=40, W=80 and patch_size=2, we get 40/2 × 80/2 = 800 tokens — manageable for full self-attention.

**Why this works:** The encoder is essentially solving an **inpainting** problem — filling in missing values given sparse observations and positional context. Self-attention allows every observed point to inform every unobserved point in a single layer, enabling the model to exploit long-range spatial correlations in the atmosphere (e.g. a pressure observation in one location constrains temperature fields hundreds of kilometres away through geostrophic balance).

### 3.3 Processor (ViT)

The processor learns atmospheric dynamics: given the current state at time t, predict the state at time t + 24h.

**Architecture:**

| Parameter       | Value   |
|-----------------|---------|
| Grid size       | (80, 40) — note: transposed from encoder |
| Patch size      | 1×1     |
| Embedding dim   | 256     |
| Depth           | 6 layers |
| Attention heads | 4       |
| MLP ratio       | 4×      |
| Input channels  | 2       |
| Output channels | 2       |

The processor uses 1×1 patches (each grid cell is a token). This means it has 80 × 40 = 3,200 tokens, and each token directly corresponds to a single grid point. This design is chosen because for temporal dynamics, the model needs to resolve fine-scale interactions between adjacent grid points (advection, diffusion, wave propagation), and coarser patch sizes would lose this resolution.

The processor is deeper (6 layers vs 4) and wider (embed_dim=256 vs 192) than the encoder: predicting how the atmosphere evolves over 24 hours is a harder task than spatial interpolation. The atmosphere is a chaotic system, and the dynamics involve nonlinear interactions across scales.

The grid dimensions are **transposed** between encoder and processor (H, W → W, H). This is a design choice that arises from how the spatial positional embeddings are structured: the processor was trained with the transposed convention, so a bridge function swaps the axes before and after the processor.

**Why this works:** Atmospheric dynamics are governed by conservation laws (mass, energy, momentum) and wave propagation. A sufficiently deep Transformer with positional embeddings can approximate these dynamics because: (1) self-attention can capture the non-local advective transport of weather systems, (2) the MLP layers can learn the nonlinear thermodynamic relationships, (3) residual connections preserve the "persistence forecast" baseline (tomorrow's weather is similar to today's), giving the network an easy starting point.

### 3.4 Multi-Lag Input Design

Rather than providing the encoder with a single snapshot, we supply observations from **three time lags** — 6h, 12h, and 24h before the target time t₀. For each input variable independently, the lag mixer randomly selects which lag to use. This serves several purposes:

1. **Temporal context**: Different lags reveal different information. A 6h-old observation is nearly current but may be missing at many stations; a 24h-old observation is less current but may come from a location not recently observed.
2. **Data augmentation**: The random lag selection during training acts as a form of augmentation, exposing the model to varied temporal contexts.
3. **Telling the model which lag was used**: The 9-channel one-hot encoding (3 lags × 3 variables) informs the model exactly which lag each variable comes from, so it can account for temporal staleness.

This design mimics real-world data assimilation, where observations arrive at irregular times and the analysis must integrate information from different time windows.

### 3.5 Synthetic Observations

Since we are training on reanalysis data (which provides complete fields everywhere), we need to simulate the sparsity and noise of real observations. The `SyntheticObservationGenerator` creates observation masks with:

- **Random point masking**: Each grid point is observed with a probability given by the observation density (e.g. 0.4 for training).
- **Block masking**: Large contiguous regions are masked out with probability `p_block`. This simulates the reality that weather stations are clustered in some regions (e.g. Europe, North America) and absent in others (e.g. oceans, deserts).
- **Gaussian noise**: Observed values are corrupted with additive Gaussian noise (σ = 0.1 during training) to simulate measurement error.

The combination of point and block masking creates a realistic pattern: some regions have dense observations, others are completely unobserved.

---

## 4. Training Procedure

### 4.1 Stage 1: Encoder Training

The encoder is trained in isolation to reconstruct Z500 and T850 from sparse, noisy observations.

**Input pipeline:**
1. For each target time t₀, load input fields from t₀−6h, t₀−12h, t₀−24h.
2. For each of the 3 input variables, randomly select which lag to use.
3. Apply synthetic observation masking and noise to the selected field.
4. Concatenate observed values, mask, and lag one-hot → 15-channel input.

**Loss:** Mean squared error (MSE) between predicted and true target fields (Z500, T850) in normalized space.

**Optimizer:** AdamW with learning rate 3×10⁻⁴.

**Global encoder training** (`encoder_global_obs04_noise01`): 50 epochs, observation density 0.4, noise σ = 0.1. The best model achieved:
- Training RMSE: 0.102 (normalized)
- Validation RMSE: 0.128 (normalized)
- RMSE by observation density:
  - Dense (40% observed): 0.128
  - Medium (10% observed): 0.356
  - Sparse (2% observed): 0.687

As expected, reconstruction quality degrades with sparser observations, but the model still produces meaningful reconstructions even at 2% density.

### 4.2 Stage 2: Processor Training

The processor is trained independently on complete fields (no masking), learning to predict x_{t+24h} from x_t for Z500 and T850.

**Input pipeline:**
1. Load pairs (x_t, x_{t+24h}) of normalized target fields.
2. The processor sees the full field at time t and predicts the full field at t+24h.

**Loss:** MSE between predicted and true fields at t+24h.

**Optimizer:** AdamW with learning rate 3×10⁻⁴, with ReduceLROnPlateau scheduler (factor 0.5, patience 5). Early stopping with patience 10.

**Global processor training** (`processor_global_trial`): 19 epochs.
- Training RMSE: 0.083 (normalized)
- Validation RMSE: 0.091 (normalized)

The processor learns that tomorrow's weather is a smooth evolution of today's, dominated by advection (weather systems moving eastward) and weak dissipation.

### 4.3 Stage 3: End-to-End Fine-Tuning

With both components pretrained, the full pipeline is fine-tuned jointly:

1. Encoder processes sparse observations → reconstructed state at t₀.
2. Reconstructed state is bridged (denormalized, renormalized, transposed) to processor space.
3. Processor rolls out K steps → predictions at t₀+24h, t₀+48h, …, t₀+K×24h.
4. Loss is computed on the rollout targets (not on t₀).

**Why fine-tune?** The encoder and processor were trained independently with different objectives. The encoder optimizes for reconstruction accuracy, but the processor needs inputs with specific statistical properties to advance stably. Fine-tuning aligns them: the encoder learns to produce outputs that are not only accurate but also well-suited as processor inputs. Conversely, the processor adapts to the encoder's typical error patterns.

**Fine-tuning supports curriculum learning** via gradual observation density/noise schedules (`--ramp-epochs`, `--obs-density-start/end`, `--noise-std-start/end`), allowing the model to first learn with easier observations before adapting to harder conditions.

**Global fine-tuning** (`finetune_global`): 3 epochs with K=1 rollout, observation density 0.3, noise σ = 0.05.
- Training RMSE: 0.138 → val RMSE: 0.164 (rollout step)
- Training t₀ RMSE: 0.126 → val t₀ RMSE: 0.145

---

## 5. Design Choices and Rationale

### 5.1 Separate Encoder and Processor

Splitting the model into an encoder and a processor serves multiple purposes:

- **Modularity**: Each component can be trained, evaluated, and improved independently. The encoder can be tested with different observation densities; the processor can be evaluated on multi-step stability without worrying about observation quality.
- **Physical interpretability**: The encoder performs spatial analysis (data assimilation), while the processor performs temporal forecasting. This mirrors the operational NWP workflow: analysis is followed by a forecast run.
- **Transfer learning**: A processor trained on clean reanalysis fields can be combined with different encoders (trained with different observation configurations), or reused across spatial domains.
- **Curriculum from GraphCast**: This encoder-processor-decoder decomposition was introduced by GraphCast and has become a standard pattern in learned weather models.

### 5.2 Normalization Strategy

Z-score normalization is applied so that the loss function weights all variables and spatial regions approximately equally. Without normalization, Z500 (values ~5,500 m) would dominate T850 (values ~275 K) by two orders of magnitude in MSE. Normalizing ensures the model learns both fields.

### 5.3 Why MSE / RMSE?

MSE is the standard loss for regression tasks and corresponds to optimizing the expected value (the best L2 estimate) of the target field. RMSE is simply its square root and has intuitive physical units — metres for Z500 (geopotential height) and Kelvin for T850 (temperature). This makes it easy to compare with operational forecast quality benchmarks.

### 5.4 Patch Size Choices

- **Encoder (2×2):** Coarser patches reduce the token count by 4×, enabling faster training. The encoder task (spatial interpolation) is relatively smooth, so 2×2 patches provide sufficient resolution.
- **Processor (1×1):** Finer patches preserve the full spatial resolution, which matters for dynamics. Weather system propagation involves grid-scale gradients, and coarser patches could blur these.

### 5.5 Pre-Norm Transformer

Both models use `norm_first=True` (pre-LayerNorm) in the Transformer layers. Pre-norm architectures are more stable during training, especially with the residual-heavy structure of Transformers, because the normalization prevents the residual stream from growing unboundedly.

---

## 6. Model Weight Locations

| Component                    | Run folder                            | Checkpoint path                                                       |
|------------------------------|---------------------------------------|------------------------------------------------------------------------|
| Encoder (Europe)             | `runs/encoder/`                       | `runs/encoder/checkpoints/best.pt`                                     |
| Encoder (Global)             | `runs/encoder_global_obs04_noise01/`  | `runs/encoder_global_obs04_noise01/checkpoints/best.pt`                |
| Processor (Europe)           | `runs/processor/`                     | `runs/processor/checkpoints/best_checkpoint.pt`                        |
| Processor (Global)           | `runs/processor_global_trial/`        | `runs/processor_global_trial/checkpoints/best_checkpoint.pt`           |
| Full pipeline (Europe)       | `runs/finetune/`                      | `runs/finetune/checkpoints/best.pt`                                    |
| Full pipeline (Global)       | `runs/finetune_global/`               | `runs/finetune_global/checkpoints/best.pt`                             |

The full pipeline checkpoint for the global model (`finetune_global`) is the primary production model. It contains both `encoder_state` and `processor_state` dictionaries.

---

## 7. Europe vs. Global: Why Regional Training Underperformed

The initial development used a **Europe crop** (~30°N–60°N, 10°W–30°E). While this allowed faster iteration (smaller grid, fewer data files), the resulting model showed significantly worse metrics compared to the global model:

- **Europe encoder** (200 epochs): val RMSE = 0.300 (normalized)
- **Global encoder** (50 epochs, same density): val RMSE = 0.128 (normalized)

The Europe fine-tuned pipeline also showed limited improvement:
- **Europe finetune**: val RMSE plateaued around 0.39–0.41 (normalized)
- **Global finetune**: val RMSE = 0.164 after only 3 epochs (normalized)

**Why?** Weather systems in Europe do not originate or remain in Europe. Atlantic storms form over the ocean, Arctic air masses sweep south, and the jet stream connects the European domain to the broader hemisphere. A model trained on only the European crop is missing critical boundary information:

1. **Truncated spatial context**: The encoder cannot see observations outside the domain that would help constrain the reconstruction inside it. An Atlantic low-pressure system approaching Europe would be invisible on the European grid until it crosses the boundary.
2. **Boundary effects on dynamics**: The processor learns to advance the state forward in time, but at the edges of a cropped domain, the "incoming" information is unknown. In operational NWP, this is handled by lateral boundary conditions from a global model — our regional processor has no such mechanism.
3. **Reduced data volume**: The Europe crop has 3,290 training files vs. 5,844 for the global set (6-hourly data is available for both, but the Europe preprocessing excluded some data).

The global model avoids all these issues. Every point on the grid has a full view of the surrounding atmosphere. Moreover, the model benefits from learning weather dynamics across diverse climate regimes (tropics, mid-latitudes, polar), which provides richer training signal and better generalisation.

This result aligns with the experience of operational weather modelling: global models consistently outperform regional models for medium-range forecasting because the atmosphere is a coupled system where distant regions influence each other through planetary-scale wave dynamics.

---

## 8. Multi-Day Forecast Evaluation

The script `scripts/eval_multiday_rmse.py` evaluates the full pipeline on the test set (year 2019) by rolling out 1–7 day forecasts. For each test sample:

1. The encoder processes sparse observations (density 0.4, noise σ = 0.1) to produce the initial state at t₀.
2. The processor advances this state by 24h per step, up to 7 steps.
3. RMSE is computed against ERA5 ground truth in physical units (metres for Z500, Kelvin for T850).

RMSE is expected to grow with lead time because:
- Errors in the initial state degrade the forecast from the start.
- The processor accumulates errors at each step (errors from step k feed into step k+1).
- The atmosphere itself is chaotic — predictability has fundamental limits, and small errors grow exponentially.

The rate of degradation indicates how well the model has learned atmospheric dynamics and how robust it is to initial state errors from the encoder.

---

## 9. Project Structure Summary

```
models/
  vit_encoder.py          # ViT encoder (sparse obs → full state)
  vit_processor.py        # ViT processor (state_t → state_{t+1})

data/
  era5_dataset.py         # Basic (x_t, x_{t+1}) pairs for processor
  multilag_dataset.py     # Multi-lag encoder dataset + rollout dataset
  end2end_dataset.py      # Builder for end-to-end training datasets
  synthetic_observations.py  # Sparse masking + noise generator

training/
  train_encoder.py        # Stage 1: encoder pretraining
  train_processor.py      # Stage 2: processor pretraining
  finetune_end2end.py     # Stage 3: end-to-end fine-tuning

utils/
  lag_mixer.py            # Random lag selection + one-hot encoding
  processor_bridge.py     # H,W ↔ W,H transpose between encoder/processor
  spec.py                 # Central constants (variables, channels, splits)
  config.py               # Project directory paths

scripts/
  eval_multiday_rmse.py   # Multi-day forecast RMSE evaluation
  compute_normalization_stats.py        # Encoder stats (Europe)
  compute_normalization_stats_global.py # Encoder stats (global)
  make_processor_stats.py              # Processor stats
  preprocess_weatherbench2_gcs_zarr.py          # Data download (Europe)
  preprocess_weatherbench2_global_gcs_zarr.py   # Data download (global)
  plot_training_curves.py              # Training curve visualization
  visualize_encoder_batch.py           # Encoder input/output visualization
```

---

## 10. Conclusion

This project demonstrates a modular, ViT-based pipeline for weather forecasting from sparse observations. The architecture is grounded in both the Transformer literature (global attention for long-range spatial dependencies) and the operational weather forecasting workflow (analysis → forecast). The progression from regional to global data, and from independent component training to end-to-end fine-tuning, follows best practices from models like GraphCast. The clear separation of concerns — observation encoding, dynamics modelling, and evaluation — allows for principled development and debugging.
