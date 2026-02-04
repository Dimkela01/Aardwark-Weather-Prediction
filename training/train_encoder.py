"""Train the ViT encoder on multi-lag synthetic observations.

Expected shapes:
- Dataset returns x_in_lags: (B, 3, H, W, 3) and y_t0: (B, H, W, 2)
- LagMixer produces x_mixed: (B, H, W, 3) and lag_onehot: (B, H, W, 9)
- Synthetic observations produce x_obs/mask: (B, H, W, 3)
- Encoder input: concat(x_obs, mask_float, lag_onehot) -> (B, H, W, 15)
- Encoder output: (B, H, W, 2)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data.multilag_dataset import MultiLagERA5Dataset
from data.era5_dataset import NormalizationStats
from data.synthetic_observations import ObservationConfig, SyntheticObservationGenerator
from models.vit_encoder import ViTEncoder, ViTEncoderConfig
from utils.lag_mixer import LagMixer


def _compute_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2)
    return torch.sqrt(mse).item()


def _load_stats(stats_path: Path) -> Tuple[NormalizationStats, NormalizationStats]:
    data = np.load(stats_path)
    if not all(k in data for k in ["input_mean", "input_std", "target_mean", "target_std"]):
        raise ValueError("Stats file missing input/target mean/std keys")
    input_stats = NormalizationStats(
        mean=data["input_mean"].tolist(), std=data["input_std"].tolist()
    )
    target_stats = NormalizationStats(
        mean=data["target_mean"].tolist(), std=data["target_std"].tolist()
    )
    return input_stats, target_stats


def _apply_observations(
    x_mixed: torch.Tensor, generator: SyntheticObservationGenerator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply synthetic observations to a batch.

    Args:
        x_mixed: (B, H, W, 3)
        generator: SyntheticObservationGenerator
    Returns:
        x_obs: (B, H, W, 3)
        mask: (B, H, W, 3)
    """
    x_obs_list = []
    mask_list = []
    for i in range(x_mixed.shape[0]):
        x_obs_i, mask_i = generator(x_mixed[i])
        x_obs_list.append(x_obs_i)
        mask_list.append(mask_i)
    return torch.stack(x_obs_list, dim=0), torch.stack(mask_list, dim=0)


def _expected_eff_density(
    density: float, grid_size: Tuple[int, int], block_size: Tuple[int, int], p_block: float
) -> float:
    h, w = grid_size
    block_h = min(block_size[0], h)
    block_w = min(block_size[1], w)
    block_frac = (block_h * block_w) / float(h * w)
    return max(0.0, density * (1.0 - p_block * block_frac))


def _evaluate_val(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    generator: SyntheticObservationGenerator,
    lag_mixer: LagMixer,
    fixed_lag_indices: torch.Tensor | None,
) -> Tuple[float, float, np.ndarray, float]:
    """Evaluate loss, RMSE, per-variable density, and overall density."""
    model.eval()
    losses = []
    rmses = []
    per_var = []
    overall = []
    with torch.no_grad():
        for x_in_lags, y_t0 in loader:
            x_in_lags = x_in_lags.to(device)
            y_t0 = y_t0.to(device)

            if fixed_lag_indices is None:
                x_mixed, lag_onehot, _ = lag_mixer(x_in_lags)
            else:
                lag_idx = fixed_lag_indices[: x_in_lags.shape[0]]
                x_mixed, lag_onehot, _ = lag_mixer(x_in_lags, lag_indices=lag_idx)

            x_obs, mask = _apply_observations(x_mixed, generator)
            mask_f = mask.to(x_mixed.dtype)

            enc_in = torch.cat([x_obs, mask_f, lag_onehot], dim=-1)
            y_hat = model(enc_in)

            loss = torch.mean((y_hat - y_t0) ** 2)
            losses.append(loss.item())
            rmses.append(_compute_rmse(y_hat, y_t0))

            per_var.append(mask_f.mean(dim=(0, 1, 2)).cpu().numpy())
            overall.append(mask_f.mean().item())
    model.train()
    return (
        float(np.mean(losses)),
        float(np.mean(rmses)),
        np.mean(np.stack(per_var, axis=0), axis=0),
        float(np.mean(overall)),
    )


def eval_rmse_by_density(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    densities: Dict[str, float],
    grid_size: Tuple[int, int],
    block_size: Tuple[int, int],
    p_block: float,
    noise_std: float,
    lag_mixer: LagMixer,
    fixed_lag_indices: torch.Tensor | None,
) -> Dict[str, Tuple[float, float]]:
    """Compute RMSE and effective density for density regimes on the val set."""
    results: Dict[str, Tuple[float, float]] = {}
    model.eval()
    with torch.no_grad():
        for name, density in densities.items():
            rmses = []
            eff_densities = []
            config = ObservationConfig(
                num_points=max(1, int(density * grid_size[0] * grid_size[1])),
                block_size=block_size,
                p_point=1.0,
                p_block=p_block,
                noise_std=noise_std,
            )
            generator = SyntheticObservationGenerator(config)
            for x_in_lags, y_t0 in loader:
                x_in_lags = x_in_lags.to(device)
                y_t0 = y_t0.to(device)

                if fixed_lag_indices is None:
                    x_mixed, lag_onehot, _ = lag_mixer(x_in_lags)
                else:
                    lag_idx = fixed_lag_indices[: x_in_lags.shape[0]]
                    x_mixed, lag_onehot, _ = lag_mixer(x_in_lags, lag_indices=lag_idx)

                x_obs, mask = _apply_observations(x_mixed, generator)
                mask_f = mask.to(x_mixed.dtype)

                enc_in = torch.cat([x_obs, mask_f, lag_onehot], dim=-1)
                y_hat = model(enc_in)

                rmses.append(_compute_rmse(y_hat, y_t0))
                eff_densities.append(mask_f.mean().item())
            results[name] = (float(np.mean(rmses)), float(np.mean(eff_densities)))
    model.train()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--suffix", type=str, default=".npz")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--run-name", type=str, default="encoder_europe")
    parser.add_argument("--obs-density", type=float, default=0.5)
    parser.add_argument("--block-size", type=int, nargs=2, default=(8, 8))
    parser.add_argument("--p-block", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.2)
    parser.add_argument("--stats-path", type=Path, default=None)
    parser.add_argument(
        "--resume-path",
        type=Path,
        default=None,
        help="Path to a checkpoint (.pt) to resume from (e.g., best.pt).",
    )
    parser.add_argument(
        "--eval-densities",
        type=str,
        default=None,
        help="Comma-separated densities for dense,medium,sparse (e.g. 0.2,0.05,0.01). "
        "If omitted, dense defaults to --obs-density and medium/sparse scale from it.",
    )
    parser.add_argument(
        "--overfit-mode",
        action="store_true",
        help="Deterministic lag choices and zero noise for sanity checks.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)

    input_norm = None
    target_norm = None
    if args.stats_path is not None:
        input_norm, target_norm = _load_stats(args.stats_path)
        print(f"Loaded normalization stats from {args.stats_path}")

    train_ds = MultiLagERA5Dataset(
        data_dir=args.train_dir.as_posix(),
        suffix=args.suffix,
        input_norm=input_norm,
        target_norm=target_norm,
    )
    val_ds = MultiLagERA5Dataset(
        data_dir=args.val_dir.as_posix(),
        suffix=args.suffix,
        input_norm=input_norm,
        target_norm=target_norm,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    sample_x, sample_y = train_ds[0]
    _, h, w, c_in = sample_x.shape
    c_out = sample_y.shape[-1]

    model = ViTEncoder(
        ViTEncoderConfig(
            grid_size=(h, w),
            in_channels=15,
            out_channels=c_out,
            patch_size=args.patch_size,
        )
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    run_dir = Path("runs") / args.run_name / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path("runs") / args.run_name / "train_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if not log_path.exists():
        with log_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "epoch",
                    "train_loss",
                    "train_rmse",
                    "train_eff_density_mslp",
                    "train_eff_density_t2m",
                    "train_eff_density_tcwv",
                    "train_eff_density_overall",
                    "val_loss",
                    "val_rmse",
                    "val_eff_density_mslp",
                    "val_eff_density_t2m",
                    "val_eff_density_tcwv",
                    "val_eff_density_overall",
                ]
            )

    best_val_rmse = float("inf")
    start_epoch = 1
    if args.resume_path is not None and args.resume_path.exists():
        ckpt = torch.load(args.resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "best_val_rmse" in ckpt:
            best_val_rmse = float(ckpt["best_val_rmse"])
        if "epoch" in ckpt:
            start_epoch = int(ckpt["epoch"]) + 1
        print(f"Resumed from {args.resume_path} (start_epoch={start_epoch})")

    expected_train_eff = _expected_eff_density(
        args.obs_density, (h, w), tuple(args.block_size), args.p_block
    )
    print(
        f"Expected effective density (train): {expected_train_eff:.4f} "
        f"(target {args.obs_density:.4f})"
    )

    obs_config = ObservationConfig(
        num_points=max(1, int(args.obs_density * h * w)),
        block_size=tuple(args.block_size),
        p_point=1.0,
        p_block=args.p_block,
        noise_std=0.0 if args.overfit_mode else args.noise_std,
    )
    obs_generator = SyntheticObservationGenerator(obs_config)
    lag_mixer = LagMixer(lag_count=3)

    fixed_lag_indices = None
    if args.overfit_mode:
        torch.manual_seed(0)
        fixed_lag_indices = torch.zeros((args.batch_size, c_in), dtype=torch.long, device=device)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        losses = []
        rmses = []
        per_var = []
        overall = []

        for x_in_lags, y_t0 in train_loader:
            x_in_lags = x_in_lags.to(device)
            y_t0 = y_t0.to(device)

            if fixed_lag_indices is None:
                x_mixed, lag_onehot, _ = lag_mixer(x_in_lags)
            else:
                lag_idx = fixed_lag_indices[: x_in_lags.shape[0]]
                x_mixed, lag_onehot, _ = lag_mixer(x_in_lags, lag_indices=lag_idx)

            x_obs, mask = _apply_observations(x_mixed, obs_generator)
            mask_f = mask.to(x_mixed.dtype)

            enc_in = torch.cat([x_obs, mask_f, lag_onehot], dim=-1)
            y_hat = model(enc_in)

            loss = torch.mean((y_hat - y_t0) ** 2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())
            rmses.append(_compute_rmse(y_hat, y_t0))
            per_var.append(mask_f.mean(dim=(0, 1, 2)).cpu().numpy())
            overall.append(mask_f.mean().item())

        train_loss = float(np.mean(losses))
        train_rmse = float(np.mean(rmses))
        train_per_var = np.mean(np.stack(per_var, axis=0), axis=0)
        train_overall = float(np.mean(overall))

        val_loss, val_rmse, val_per_var, val_overall = _evaluate_val(
            model, val_loader, device, obs_generator, lag_mixer, fixed_lag_indices
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss {train_loss:.4f} | train_rmse {train_rmse:.4f} | "
            f"train_eff_density {train_overall:.4f} | "
            f"val_loss {val_loss:.4f} | val_rmse {val_rmse:.4f} | "
            f"val_eff_density {val_overall:.4f}"
        )

        with log_path.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.6f}",
                    f"{train_rmse:.6f}",
                    f"{train_per_var[0]:.6f}",
                    f"{train_per_var[1]:.6f}",
                    f"{train_per_var[2]:.6f}",
                    f"{train_overall:.6f}",
                    f"{val_loss:.6f}",
                    f"{val_rmse:.6f}",
                    f"{val_per_var[0]:.6f}",
                    f"{val_per_var[1]:.6f}",
                    f"{val_per_var[2]:.6f}",
                    f"{val_overall:.6f}",
                ]
            )

        ckpt_path = run_dir / f"epoch_{epoch:03d}.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config": vars(args),
            },
            ckpt_path,
        )

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_path = run_dir / "best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": vars(args),
                    "best_val_rmse": best_val_rmse,
                },
                best_path,
            )
            print(
                f"New best checkpoint saved: {best_path} "
                f"(val_rmse={best_val_rmse:.4f})"
            )

    if args.eval_densities is None:
        densities = {
            "dense": args.obs_density,
            "medium": args.obs_density * 0.25,
            "sparse": args.obs_density * 0.05,
        }
    else:
        vals = [float(v) for v in args.eval_densities.split(",")]
        if len(vals) != 3:
            raise ValueError("--eval-densities must have three comma-separated values")
        densities = {"dense": vals[0], "medium": vals[1], "sparse": vals[2]}

    rmse_by_density = eval_rmse_by_density(
        model=model,
        loader=val_loader,
        device=device,
        densities=densities,
        grid_size=(h, w),
        block_size=tuple(args.block_size),
        p_block=args.p_block,
        noise_std=0.0 if args.overfit_mode else args.noise_std,
        lag_mixer=lag_mixer,
        fixed_lag_indices=fixed_lag_indices,
    )
    for name, (rmse, eff_density) in rmse_by_density.items():
        expected_eff = _expected_eff_density(
            densities[name], (h, w), tuple(args.block_size), args.p_block
        )
        print(
            f"val_rmse_{name}: {rmse:.4f} | eff_density_{name}: {eff_density:.4f} "
            f"(expected ~{expected_eff:.4f}, target {densities[name]:.4f})"
        )

    density_summary = {
        "densities": densities,
        "results": {
            name: {
                "rmse": rmse,
                "effective_density": eff_density,
                "expected_effective_density": _expected_eff_density(
                    densities[name], (h, w), tuple(args.block_size), args.p_block
                ),
            }
            for name, (rmse, eff_density) in rmse_by_density.items()
        },
    }
    summary_path = Path("runs") / args.run_name / "density_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w") as f:
        json.dump(density_summary, f, indent=2)
    print(f"Saved density summary to {summary_path}")


if __name__ == "__main__":
    main()
