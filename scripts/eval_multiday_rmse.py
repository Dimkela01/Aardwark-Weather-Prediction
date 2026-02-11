"""Evaluate the full pipeline (encoder + processor) for multi-day ahead predictions.

Loads the best finetuned checkpoint, runs the full encode->rollout pipeline
on the test set, and computes per-variable RMSE at each forecast lead time.
Produces a plot of RMSE vs. days ahead.

The encoder input pipeline is reproduced exactly as in training:
  - MultiLagRolloutDataset loads lagged inputs (t0-6h, t0-12h, t0-24h) and
    normalizes them with encoder input/target stats.
  - LagMixer selects a lag per variable and builds one-hot encoding.
  - SyntheticObservationGenerator applies sparse masking and noise.
  - Encoder input: concat(x_obs, mask_float, lag_onehot) -> (B, H, W, 15).
  - Encoder output: (B, H, W, 2) in encoder-target-normalized space.
  - Bridge to processor space (transpose H<->W, re-normalize if needed).
  - Processor rolls out K steps of 24h each.
  - RMSE is computed in physical units (denormalized) for each lead time.
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path
from contextlib import contextmanager
from typing import List, Tuple

import pathlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

# Ensure project root is on path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data.end2end_dataset import build_end2end_datasets
from data.era5_dataset import NormalizationStats
from data.multilag_dataset import MultiLagRolloutDataset
from data.synthetic_observations import ObservationConfig, SyntheticObservationGenerator
from models.vit_encoder import ViTEncoder, ViTEncoderConfig
from models.vit_processor import ViTProcessor, ViTProcessorConfig
from utils.lag_mixer import LagMixer
from utils.processor_bridge import encoder_to_processor


# ---------------------------------------------------------------------------
# Normalization helpers (same as finetune_end2end.py)
# ---------------------------------------------------------------------------

def _load_encoder_stats(path: Path) -> Tuple[NormalizationStats, NormalizationStats]:
    data = np.load(path)
    input_stats = NormalizationStats(
        mean=data["input_mean"].tolist(), std=data["input_std"].tolist()
    )
    target_stats = NormalizationStats(
        mean=data["target_mean"].tolist(), std=data["target_std"].tolist()
    )
    return input_stats, target_stats


def _load_processor_stats(path: Path) -> NormalizationStats:
    data = np.load(path)
    return NormalizationStats(mean=data["mean"].tolist(), std=data["std"].tolist())


def _normalize(x: torch.Tensor, stats: NormalizationStats) -> torch.Tensor:
    mean = torch.tensor(stats.mean, dtype=x.dtype, device=x.device)
    std = torch.tensor(stats.std, dtype=x.dtype, device=x.device)
    return (x - mean) / std


def _denormalize(x: torch.Tensor, stats: NormalizationStats) -> torch.Tensor:
    mean = torch.tensor(stats.mean, dtype=x.dtype, device=x.device)
    std = torch.tensor(stats.std, dtype=x.dtype, device=x.device)
    return x * std + mean


# ---------------------------------------------------------------------------
# Observation masking (same as finetune_end2end.py)
# ---------------------------------------------------------------------------

def _apply_observations(
    x_mixed: torch.Tensor, generator: SyntheticObservationGenerator
) -> Tuple[torch.Tensor, torch.Tensor]:
    x_obs_list, mask_list = [], []
    for i in range(x_mixed.shape[0]):
        x_obs_i, mask_i = generator(x_mixed[i])
        x_obs_list.append(x_obs_i)
        mask_list.append(mask_i)
    return torch.stack(x_obs_list, dim=0), torch.stack(mask_list, dim=0)


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------

def _rollout(processor: nn.Module, y0_proc: torch.Tensor, k: int) -> torch.Tensor:
    """Roll out processor for k steps.

    Args:
        y0_proc: (B, W, H, 2) in processor convention.
    Returns:
        y_seq: (K+1, B, W, H, 2) including the initial state.
    """
    seq = [y0_proc]
    cur = y0_proc
    for _ in range(k):
        cur = processor(cur)
        seq.append(cur)
    return torch.stack(seq, dim=0)


# ---------------------------------------------------------------------------
# Checkpoint loading helpers (same as finetune_end2end.py)
# ---------------------------------------------------------------------------

@contextmanager
def _safe_torch_load():
    original_windows_path = None
    original_posix_path = None
    original_local_module = None
    injected_local = False
    if sys.platform != "win32":
        original_windows_path = getattr(pathlib, "WindowsPath", None)
        pathlib.WindowsPath = pathlib.PosixPath
    else:
        original_posix_path = pathlib.PosixPath
        pathlib.PosixPath = pathlib.WindowsPath

    if "pathlib._local" in sys.modules:
        original_local_module = sys.modules["pathlib._local"]
    else:
        local_mod = types.ModuleType("pathlib._local")
        local_mod.Path = pathlib.Path
        local_mod.PosixPath = pathlib.PosixPath
        local_mod.WindowsPath = pathlib.WindowsPath
        sys.modules["pathlib._local"] = local_mod
        injected_local = True

    try:
        if hasattr(torch.serialization, "safe_globals"):
            allowed = [pathlib.WindowsPath, pathlib.PosixPath]
            local_mod = sys.modules.get("pathlib._local")
            if local_mod is not None:
                allowed.extend([
                    getattr(local_mod, "Path", None),
                    getattr(local_mod, "PosixPath", None),
                    getattr(local_mod, "WindowsPath", None),
                ])
            allowed = [item for item in allowed if item is not None]
            with torch.serialization.safe_globals(allowed):
                yield
        else:
            yield
    finally:
        if original_windows_path is not None:
            pathlib.WindowsPath = original_windows_path
        if original_posix_path is not None:
            pathlib.PosixPath = original_posix_path
        if injected_local:
            del sys.modules["pathlib._local"]
        elif original_local_module is not None:
            sys.modules["pathlib._local"] = original_local_module


def _load_checkpoint(path: Path, device: torch.device) -> dict:
    """Load a full checkpoint dict, tolerating Path objects in pickles."""
    with _safe_torch_load():
        try:
            ckpt = torch.load(path, map_location=device, weights_only=True)
        except Exception as exc:
            msg = str(exc)
            if "Weights only load failed" not in msg and "Unsupported global" not in msg:
                raise
            print(f"[warn] weights-only load failed, retrying full load.")
            ckpt = torch.load(path, map_location=device, weights_only=False)
    return ckpt


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate multi-day ahead RMSE for the full encoder+processor pipeline."
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=Path("data/test_global"),
        help="Test data directory with 6-hourly .npz files.",
    )
    parser.add_argument(
        "--encoder-stats",
        type=Path,
        default=Path("data/encoder_normalization_stats_global.npz"),
    )
    parser.add_argument(
        "--processor-stats",
        type=Path,
        default=Path("data/normalization_stats_global.npz"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/finetune_global/checkpoints/best.pt"),
        help="Path to finetuned best checkpoint (contains encoder_state + processor_state).",
    )
    parser.add_argument("--max-days", type=int, default=7, help="Max forecast lead in days.")
    parser.add_argument("--rollout-step-hours", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--obs-density", type=float, default=0.4,
                        help="Observation density (encoder_global_obs04 used 0.4).")
    parser.add_argument("--block-size", type=int, nargs=2, default=(6, 6))
    parser.add_argument("--p-block", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.1,
                        help="Observation noise std (encoder_global_obs04_noise01 used 0.1).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/finetune_global/evaluation"),
        help="Directory to save the RMSE plot and CSV.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    # -----------------------------------------------------------------------
    # 1. Load normalization stats
    # -----------------------------------------------------------------------
    input_stats, target_stats = _load_encoder_stats(args.encoder_stats)
    processor_stats = _load_processor_stats(args.processor_stats)
    print(f"Encoder input stats:  mean={input_stats.mean}, std={input_stats.std}")
    print(f"Encoder target stats: mean={target_stats.mean}, std={target_stats.std}")
    print(f"Processor stats:      mean={processor_stats.mean}, std={processor_stats.std}")

    # -----------------------------------------------------------------------
    # 2. Build test dataset with enough rollout steps
    # -----------------------------------------------------------------------
    rollout_k = args.max_days  # each step = rollout_step_hours ahead
    test_ds = MultiLagRolloutDataset(
        data_dir=args.test_dir.as_posix(),
        suffix=".npz",
        input_norm=input_stats,
        target_norm=target_stats,
        rollout_steps=rollout_k,
        rollout_step_hours=args.rollout_step_hours,
    )
    print(f"Test samples: {len(test_ds)} (rollout_k={rollout_k}, step={args.rollout_step_hours}h)")

    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    # -----------------------------------------------------------------------
    # 3. Determine grid dimensions from data
    # -----------------------------------------------------------------------
    x_in_lags, y_seq = test_ds[0]
    _, h, w, _c_in = x_in_lags.shape  # (3, H, W, 3)
    c_out = y_seq.shape[-1]           # 2 (Z500, T850)
    print(f"Grid: H={h}, W={w}, C_out={c_out}")

    # -----------------------------------------------------------------------
    # 4. Build models with matching architecture
    # -----------------------------------------------------------------------
    encoder = ViTEncoder(
        ViTEncoderConfig(
            grid_size=(h, w),
            in_channels=15,       # x_obs(3) + mask(3) + lag_onehot(9)
            out_channels=c_out,
            patch_size=args.patch_size,
        )
    ).to(device)

    processor = ViTProcessor(
        ViTProcessorConfig(
            grid_size=(w, h),     # processor uses transposed grid
            in_channels=c_out,
            out_channels=c_out,
            embed_dim=256,
            depth=6,
            num_heads=4,
        )
    ).to(device)

    # -----------------------------------------------------------------------
    # 5. Load checkpoint
    # -----------------------------------------------------------------------
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = _load_checkpoint(args.checkpoint, device)

    if "encoder_state" in ckpt:
        encoder.load_state_dict(ckpt["encoder_state"])
    elif "model_state" in ckpt:
        encoder.load_state_dict(ckpt["model_state"])
    else:
        raise KeyError("Checkpoint has no 'encoder_state' or 'model_state' key.")

    if "processor_state" in ckpt:
        processor.load_state_dict(ckpt["processor_state"])
    else:
        raise KeyError("Checkpoint has no 'processor_state' key.")

    if "config" in ckpt:
        print(f"Checkpoint trained config: {ckpt['config']}")

    encoder.eval()
    processor.eval()
    total_params = sum(p.numel() for p in encoder.parameters()) + \
                   sum(p.numel() for p in processor.parameters())
    print(f"Total parameters (encoder + processor): {total_params:,}")

    # -----------------------------------------------------------------------
    # 6. Set up observation generator and lag mixer
    # -----------------------------------------------------------------------
    obs_config = ObservationConfig(
        num_points=max(1, int(args.obs_density * h * w)),
        block_size=tuple(args.block_size),
        p_point=1.0,
        p_block=args.p_block,
        noise_std=args.noise_std,
    )
    obs_generator = SyntheticObservationGenerator(obs_config)
    lag_mixer = LagMixer(lag_count=3)
    print(
        f"Observation config: density={args.obs_density}, "
        f"block_size={args.block_size}, p_block={args.p_block}, "
        f"noise_std={args.noise_std}"
    )

    # -----------------------------------------------------------------------
    # 7. Run evaluation
    # -----------------------------------------------------------------------
    # Accumulators: per-step squared errors (sum) and counts
    # Steps 0..rollout_k: step 0 = encoder t0, steps 1..K = processor rollout
    var_names = ["Z500", "T850"]
    n_steps = rollout_k + 1  # including t0
    step_se = np.zeros((n_steps, c_out))   # sum of squared errors
    step_count = np.zeros((n_steps,))      # number of grid points

    print(f"\nRunning multi-day evaluation over {len(test_loader)} batches...")
    with torch.no_grad():
        for batch_idx, (x_in_lags, y_seq) in enumerate(test_loader, start=1):
            x_in_lags = x_in_lags.to(device)  # (B, 3, H, W, 3)
            y_seq = y_seq.to(device)           # (B, K+1, H, W, 2)

            # --- Encoder pipeline (matches training exactly) ---
            x_mixed, lag_onehot, _ = lag_mixer(x_in_lags)
            x_obs, mask = _apply_observations(x_mixed, obs_generator)
            enc_in = torch.cat([x_obs, mask.to(x_obs.dtype), lag_onehot], dim=-1)
            y_hat_t0 = encoder(enc_in)  # (B, H, W, 2) in target-normalized space

            # --- Bridge to processor ---
            y_hat_phys = _denormalize(y_hat_t0, target_stats)
            y_hat_proc = _normalize(y_hat_phys, processor_stats)
            y_hat_proc = encoder_to_processor(y_hat_proc)  # (B, W, H, 2)

            # --- Rollout ---
            y_pred_seq = _rollout(processor, y_hat_proc, rollout_k)  # (K+1, B, W, H, 2)
            y_pred_seq = y_pred_seq.permute(1, 0, 3, 2, 4)          # (B, K+1, H, W, 2)

            # --- Denormalize predictions and targets to physical units ---
            B = y_pred_seq.shape[0]
            for step in range(n_steps):
                if step == 0:
                    # Encoder output is in target-normalized space
                    pred_phys = _denormalize(y_hat_t0, target_stats)
                else:
                    # Processor outputs are in processor-normalized space
                    pred_proc = y_pred_seq[:, step]  # (B, H, W, 2)
                    pred_phys = _denormalize(pred_proc, processor_stats)

                target_phys = _denormalize(y_seq[:, step], target_stats)  # (B, H, W, 2)

                se = (pred_phys - target_phys) ** 2  # (B, H, W, 2)
                step_se[step] += se.sum(dim=(0, 1, 2)).cpu().numpy()  # sum over B, H, W
                step_count[step] += B * h * w

            if batch_idx % 50 == 0 or batch_idx == len(test_loader):
                print(f"  Batch {batch_idx}/{len(test_loader)}")

    # -----------------------------------------------------------------------
    # 8. Compute RMSE per step per variable
    # -----------------------------------------------------------------------
    rmse = np.sqrt(step_se / step_count[:, None])  # (n_steps, c_out)

    print("\n" + "=" * 60)
    print("Multi-day RMSE (physical units)")
    print("=" * 60)
    header = f"{'Lead':>8s}"
    for v in var_names:
        header += f"  {v:>12s}"
    print(header)
    print("-" * 60)
    for step in range(n_steps):
        if step == 0:
            label = "t0 (enc)"
        else:
            hours = step * args.rollout_step_hours
            label = f"+{hours}h ({step}d)"
        row = f"{label:>8s}"
        for v_idx in range(c_out):
            row += f"  {rmse[step, v_idx]:12.4f}"
        print(row)
    print("=" * 60)

    # -----------------------------------------------------------------------
    # 9. Save results
    # -----------------------------------------------------------------------
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Save CSV
    csv_path = args.output_dir / "multiday_rmse.csv"
    import csv
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "lead_hours"] + [f"rmse_{v}" for v in var_names])
        for step in range(n_steps):
            hours = 0 if step == 0 else step * args.rollout_step_hours
            row = [step, hours] + [f"{rmse[step, v]:.6f}" for v in range(c_out)]
            writer.writerow(row)
    print(f"\nSaved RMSE table to {csv_path}")

    # -----------------------------------------------------------------------
    # 10. Plot RMSE vs days ahead
    # -----------------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        steps = np.arange(n_steps)
        hours = np.array([0] + [s * args.rollout_step_hours for s in range(1, n_steps)])
        days = hours / 24.0

        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
        colors = ["#1f77b4", "#d62728"]
        units = ["m", "K"]

        for v_idx, (vname, unit, color) in enumerate(zip(var_names, units, colors)):
            ax = axes[v_idx]
            ax.plot(days, rmse[:, v_idx], "o-", color=color, linewidth=2, markersize=6)
            ax.set_xlabel("Forecast lead time (days)", fontsize=12)
            ax.set_ylabel(f"RMSE ({unit})", fontsize=12)
            ax.set_title(f"{vname} RMSE vs. lead time", fontsize=13)
            ax.set_xticks(days)
            ax.set_xticklabels([f"{d:.0f}" for d in days])
            ax.grid(True, alpha=0.3)

            # Annotate each point
            for i, (d, r) in enumerate(zip(days, rmse[:, v_idx])):
                label = "t0" if i == 0 else f"+{int(hours[i])}h"
                ax.annotate(
                    f"{r:.1f}",
                    (d, r),
                    textcoords="offset points",
                    xytext=(0, 10),
                    ha="center",
                    fontsize=8,
                )

        fig.suptitle("Full Pipeline: Multi-day Ahead Prediction RMSE", fontsize=14, y=1.02)
        fig.tight_layout()
        plot_path = args.output_dir / "multiday_rmse.png"
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        print(f"Saved RMSE plot to {plot_path}")
        plt.close(fig)

        # Also make a combined plot
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        for v_idx, (vname, unit, color) in enumerate(zip(var_names, units, colors)):
            # Normalize each variable to % of its t0 RMSE for comparison
            ax2.plot(
                days[1:],  # skip t0 for rollout-only view
                rmse[1:, v_idx],
                "o-",
                color=color,
                linewidth=2,
                markersize=6,
                label=f"{vname} ({unit})",
            )
        ax2.set_xlabel("Forecast lead time (days)", fontsize=12)
        ax2.set_ylabel("RMSE", fontsize=12)
        ax2.set_title("Rollout RMSE vs. Forecast Lead Time", fontsize=13)
        ax2.set_xticks(days[1:])
        ax2.set_xticklabels([f"{d:.0f}" for d in days[1:]])
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        fig2.tight_layout()
        plot2_path = args.output_dir / "multiday_rmse_combined.png"
        fig2.savefig(plot2_path, dpi=150, bbox_inches="tight")
        print(f"Saved combined RMSE plot to {plot2_path}")
        plt.close(fig2)

    except ImportError:
        print("[warn] matplotlib not available; skipping plot generation.")

    print("\nDone.")


if __name__ == "__main__":
    main()
