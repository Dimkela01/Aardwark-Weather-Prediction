"""Visualize encoder inputs/outputs for a batch.

Generates PNGs showing:
- Observed inputs (MSLP, T2M, TCWV)
- Masks per variable
- Targets (Z500, T850)
- Reconstructions and error maps
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from data.multilag_dataset import MultiLagERA5Dataset
from data.era5_dataset import NormalizationStats
from data.synthetic_observations import ObservationConfig, SyntheticObservationGenerator
from models.vit_encoder import ViTEncoder, ViTEncoderConfig
from utils.lag_mixer import LagMixer


def _load_stats(stats_path: Path) -> tuple[NormalizationStats, NormalizationStats]:
    data = np.load(stats_path)
    input_stats = NormalizationStats(
        mean=data["input_mean"].tolist(), std=data["input_std"].tolist()
    )
    target_stats = NormalizationStats(
        mean=data["target_mean"].tolist(), std=data["target_std"].tolist()
    )
    return input_stats, target_stats


def _apply_observations(x_mixed: torch.Tensor, generator: SyntheticObservationGenerator):
    x_obs_list = []
    mask_list = []
    for i in range(x_mixed.shape[0]):
        x_obs_i, mask_i = generator(x_mixed[i])
        x_obs_list.append(x_obs_i)
        mask_list.append(mask_i)
    return torch.stack(x_obs_list, dim=0), torch.stack(mask_list, dim=0)


def _save_sample(
    out_dir: Path,
    idx: int,
    x_obs: np.ndarray,
    mask: np.ndarray,
    y_true: np.ndarray,
    y_hat: np.ndarray,
    transpose_for_plot: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    if transpose_for_plot:
        x_obs = np.transpose(x_obs, (1, 0, 2))
        mask = np.transpose(mask, (1, 0, 2))
        y_true = np.transpose(y_true, (1, 0, 2))
        y_hat = np.transpose(y_hat, (1, 0, 2))

    # Inputs and masks
    names_in = ["mslp", "t2m", "tcwv"]
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for i in range(3):
        vmin = float(np.min(x_obs[:, :, i]))
        vmax = float(np.max(x_obs[:, :, i]))
        axes[0, i].imshow(x_obs[:, :, i], cmap="viridis", vmin=vmin, vmax=vmax)
        axes[0, i].set_title(f"{names_in[i]}_obs")
        axes[0, i].axis("off")

        axes[1, i].imshow(mask[:, :, i], cmap="gray")
        axes[1, i].set_title(f"{names_in[i]}_mask")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(out_dir / f"sample_{idx:02d}_inputs_masks.png", dpi=150)
    plt.close()

    # Targets, recon, error
    names_out = ["z500", "t850"]
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for i in range(2):
        vmin = float(np.min(y_true[:, :, i]))
        vmax = float(np.max(y_true[:, :, i]))
        axes[i, 0].imshow(y_true[:, :, i], cmap="viridis", vmin=vmin, vmax=vmax)
        axes[i, 0].set_title(f"{names_out[i]}_true")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(y_hat[:, :, i], cmap="viridis", vmin=vmin, vmax=vmax)
        axes[i, 1].set_title(f"{names_out[i]}_recon")
        axes[i, 1].axis("off")

        err = y_hat[:, :, i] - y_true[:, :, i]
        vmax_err = float(np.max(np.abs(err)))
        axes[i, 2].imshow(err, cmap="coolwarm", vmin=-vmax_err, vmax=vmax_err)
        axes[i, 2].set_title(f"{names_out[i]}_error")
        axes[i, 2].axis("off")

    plt.tight_layout()
    plt.savefig(out_dir / f"sample_{idx:02d}_targets_recon.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--stats-path", type=Path, required=True)
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--suffix", type=str, default=".npz")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--obs-density", type=float, default=0.2)
    parser.add_argument("--block-size", type=int, nargs=2, default=(6, 6))
    parser.add_argument("--p-block", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/encoder_europe/visuals"))
    parser.add_argument("--num-samples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--transpose-for-plot", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)

    input_norm, target_norm = _load_stats(args.stats_path)
    ds = MultiLagERA5Dataset(
        data_dir=args.data_dir.as_posix(),
        suffix=args.suffix,
        input_norm=input_norm,
        target_norm=target_norm,
    )

    x_in_lags, y_t0 = ds[0]
    _, h, w, _c_in = x_in_lags.shape
    c_out = y_t0.shape[-1]

    model = ViTEncoder(
        ViTEncoderConfig(
            grid_size=(h, w),
            in_channels=15,
            out_channels=c_out,
            patch_size=args.patch_size,
        )
    ).to(device)

    ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    obs_config = ObservationConfig(
        num_points=max(1, int(args.obs_density * h * w)),
        block_size=tuple(args.block_size),
        p_point=1.0,
        p_block=args.p_block,
        noise_std=args.noise_std,
    )
    generator = SyntheticObservationGenerator(obs_config)
    lag_mixer = LagMixer(lag_count=3)

    for idx in range(args.num_samples):
        x_in_lags, y_t0 = ds[idx]
        x_in_lags = x_in_lags.unsqueeze(0).to(device)
        y_t0 = y_t0.unsqueeze(0).to(device)

        x_mixed, lag_onehot, _ = lag_mixer(x_in_lags)
        x_obs, mask = _apply_observations(x_mixed, generator)
        mask_f = mask.to(x_obs.dtype)
        enc_in = torch.cat([x_obs, mask_f, lag_onehot], dim=-1)

        with torch.no_grad():
            y_hat = model(enc_in)

        _save_sample(
            args.out_dir,
            idx,
            x_obs[0].cpu().numpy(),
            mask[0].cpu().numpy(),
            y_t0[0].cpu().numpy(),
            y_hat[0].cpu().numpy(),
            transpose_for_plot=args.transpose_for_plot,
        )

    print(f"Saved visuals to {args.out_dir}")


if __name__ == "__main__":
    main()
