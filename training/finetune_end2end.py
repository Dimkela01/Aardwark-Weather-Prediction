"""End-to-end fine-tuning: encoder + processor rollout.

Pipeline:
- Load lagged inputs and target sequence (t0..tK).
- Mix lags per variable, apply sparse observations.
- Encoder predicts y_hat_t0 (Z500/T850).
- Transpose encoder output for processor input.
- Roll out K steps with processor (daily by default).
- Compute MSE on rollout targets.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Tuple

import numpy as np
import pathlib
from contextlib import contextmanager
import sys
import torch
from torch import nn
from torch.utils.data import DataLoader

from data.multilag_dataset import MultiLagRolloutDataset
from data.era5_dataset import NormalizationStats
from data.synthetic_observations import ObservationConfig, SyntheticObservationGenerator
from models.vit_encoder import ViTEncoder, ViTEncoderConfig
from models.vit_processor import ViTProcessor, ViTProcessorConfig
from utils.lag_mixer import LagMixer
from utils.processor_bridge import encoder_to_processor


def _load_encoder_stats(stats_path: Path) -> Tuple[NormalizationStats, NormalizationStats]:
    data = np.load(stats_path)
    input_stats = NormalizationStats(
        mean=data["input_mean"].tolist(), std=data["input_std"].tolist()
    )
    target_stats = NormalizationStats(
        mean=data["target_mean"].tolist(), std=data["target_std"].tolist()
    )
    return input_stats, target_stats


def _load_processor_stats(stats_path: Path) -> NormalizationStats:
    data = np.load(stats_path)
    if "mean" not in data or "std" not in data:
        raise ValueError("Processor stats must contain mean/std")
    return NormalizationStats(mean=data["mean"].tolist(), std=data["std"].tolist())


def _normalize(x: torch.Tensor, stats: NormalizationStats) -> torch.Tensor:
    mean = torch.tensor(stats.mean, dtype=x.dtype, device=x.device)
    std = torch.tensor(stats.std, dtype=x.dtype, device=x.device)
    return (x - mean) / std


def _denormalize(x: torch.Tensor, stats: NormalizationStats) -> torch.Tensor:
    mean = torch.tensor(stats.mean, dtype=x.dtype, device=x.device)
    std = torch.tensor(stats.std, dtype=x.dtype, device=x.device)
    return x * std + mean


def _apply_observations(x_mixed: torch.Tensor, generator: SyntheticObservationGenerator):
    x_obs_list = []
    mask_list = []
    for i in range(x_mixed.shape[0]):
        x_obs_i, mask_i = generator(x_mixed[i])
        x_obs_list.append(x_obs_i)
        mask_list.append(mask_i)
    return torch.stack(x_obs_list, dim=0), torch.stack(mask_list, dim=0)


def _rollout(
    processor: nn.Module,
    y0_proc: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """Roll out processor for k steps.

    Args:
        y0_proc: (B, W, H, 2) in processor convention.
    Returns:
        y_seq: (K+1, B, W, H, 2)
    """
    seq = [y0_proc]
    cur = y0_proc
    for _ in range(k):
        cur = processor(cur)
        seq.append(cur)
    return torch.stack(seq, dim=0)


@contextmanager
def _safe_torch_load():
    original_windows_path = None
    if sys.platform != "win32":
        # Allow WindowsPath to unpickle on non-Windows by aliasing to PosixPath.
        original_windows_path = getattr(pathlib, "WindowsPath", None)
        pathlib.WindowsPath = pathlib.PosixPath  # type: ignore[assignment]

    try:
        if hasattr(torch.serialization, "safe_globals"):
            with torch.serialization.safe_globals([pathlib.WindowsPath, pathlib.PosixPath]):
                yield
        else:
            yield
    finally:
        if original_windows_path is not None:
            pathlib.WindowsPath = original_windows_path  # type: ignore[assignment]


def _load_state_dict(path: Path, device: torch.device, label: str) -> dict:
    """Load a checkpoint state dict, tolerating Path objects in pickles.

    Tries weights_only=True first. If that fails due to unsupported globals,
    retries with weights_only=False inside a safe_globals context.
    """
    with _safe_torch_load():
        try:
            ckpt = torch.load(path, map_location=device, weights_only=True)
        except Exception as exc:  # noqa: BLE001 - keep fallback explicit
            msg = str(exc)
            if "Weights only load failed" not in msg and "Unsupported global" not in msg:
                raise
            print(f"[warn] {label} weights-only load failed, retrying full load.")
            ckpt = torch.load(path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict) and "model_state" in ckpt:
        return ckpt["model_state"]
    if isinstance(ckpt, dict):
        return ckpt
    raise TypeError(f"Unexpected checkpoint format for {label}: {type(ckpt)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--suffix", type=str, default=".npz")
    parser.add_argument("--encoder-stats", type=Path, required=True)
    parser.add_argument("--processor-stats", type=Path, required=True)
    parser.add_argument("--encoder-ckpt", type=Path, required=True)
    parser.add_argument("--processor-ckpt", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--obs-density", type=float, default=0.3)
    parser.add_argument("--block-size", type=int, nargs=2, default=(6, 6))
    parser.add_argument("--p-block", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--freeze-processor", action="store_true")
    parser.add_argument("--rollout-k", type=int, default=2)
    parser.add_argument("--rollout-step-hours", type=int, default=24)
    args = parser.parse_args()

    device = torch.device(args.device)

    input_stats, target_stats = _load_encoder_stats(args.encoder_stats)
    processor_stats = _load_processor_stats(args.processor_stats)

    train_ds = MultiLagRolloutDataset(
        data_dir=args.train_dir.as_posix(),
        suffix=args.suffix,
        input_norm=input_stats,
        target_norm=target_stats,
        rollout_steps=args.rollout_k,
        rollout_step_hours=args.rollout_step_hours,
    )
    val_ds = MultiLagRolloutDataset(
        data_dir=args.val_dir.as_posix(),
        suffix=args.suffix,
        input_norm=input_stats,
        target_norm=target_stats,
        rollout_steps=args.rollout_k,
        rollout_step_hours=args.rollout_step_hours,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    x_in_lags, y_seq = train_ds[0]
    _, h, w, _c_in = x_in_lags.shape
    c_out = y_seq.shape[-1]

    encoder = ViTEncoder(
        ViTEncoderConfig(
            grid_size=(h, w),
            in_channels=15,
            out_channels=c_out,
        )
    ).to(device)

    processor = ViTProcessor(
        ViTProcessorConfig(
            grid_size=(w, h),
            in_channels=c_out,
            out_channels=c_out,
            embed_dim=256,
            depth=6,
            num_heads=4,
        )
    ).to(device)

    # Load checkpoints (weights-only first, fallback to full load if needed)
    encoder.load_state_dict(_load_state_dict(args.encoder_ckpt, device, "encoder"))
    processor.load_state_dict(_load_state_dict(args.processor_ckpt, device, "processor"))

    if args.freeze_processor:
        for p in processor.parameters():
            p.requires_grad = False

    params = list(encoder.parameters()) + [p for p in processor.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)

    obs_config = ObservationConfig(
        num_points=max(1, int(args.obs_density * h * w)),
        block_size=tuple(args.block_size),
        p_point=1.0,
        p_block=args.p_block,
        noise_std=args.noise_std,
    )
    obs_generator = SyntheticObservationGenerator(obs_config)
    lag_mixer = LagMixer(lag_count=3)

    def run_epoch(loader: DataLoader, train: bool) -> tuple[float, float]:
        encoder.train(train)
        processor.train(train and not args.freeze_processor)
        losses = []
        mses = []

        for x_in_lags, y_seq in loader:
            x_in_lags = x_in_lags.to(device)
            y_seq = y_seq.to(device)  # (B, K+1, H, W, 2)

            x_mixed, lag_onehot, _ = lag_mixer(x_in_lags)
            x_obs, mask = _apply_observations(x_mixed, obs_generator)
            enc_in = torch.cat([x_obs, mask.to(x_obs.dtype), lag_onehot], dim=-1)

            y_hat_t0 = encoder(enc_in)  # (B, H, W, 2)

            # Normalize to processor stats if needed
            y_hat_phys = _denormalize(y_hat_t0, target_stats)
            y_hat_proc = _normalize(y_hat_phys, processor_stats)

            y_hat_proc = encoder_to_processor(y_hat_proc)  # (B, W, H, 2)
            y_pred_seq = _rollout(processor, y_hat_proc, args.rollout_k)  # (K+1, B, W, H, 2)

            # Convert predictions back to encoder convention for loss
            y_pred_seq = y_pred_seq.permute(1, 0, 3, 2, 4)  # (B, K+1, H, W, 2)

            # Compute MSE over rollout steps (exclude t0)
            mse = torch.mean((y_pred_seq[:, 1:] - y_seq[:, 1:]) ** 2)
            loss = mse

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            losses.append(loss.item())
            mses.append(mse.item())

        mean_loss = float(np.mean(losses))
        mean_mse = float(np.mean(mses))
        rmse = float(np.sqrt(mean_mse))
        return mean_loss, rmse

    run_dir = Path("runs/finetune/checkpoints")
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path("runs/finetune/train_log.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    header = ["epoch", "train_loss", "val_loss", "train_rmse", "val_rmse"]
    if log_path.exists():
        with log_path.open("r") as f:
            first = f.readline().strip()
        if first != ",".join(header):
            log_path = log_path.with_name("train_log_with_rmse.csv")
    if not log_path.exists():
        with log_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)

    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_rmse = run_epoch(train_loader, train=True)
        val_loss, val_rmse = run_epoch(val_loader, train=False)
        print(
            f"Epoch {epoch:03d} | train_loss {train_loss:.6f} | val_loss {val_loss:.6f} "
            f"| train_rmse {train_rmse:.6f} | val_rmse {val_rmse:.6f}"
        )

        with log_path.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.6f}",
                    f"{val_loss:.6f}",
                    f"{train_rmse:.6f}",
                    f"{val_rmse:.6f}",
                ]
            )

        ckpt_path = run_dir / f"epoch_{epoch:03d}.pt"
        torch.save(
            {
                "epoch": epoch,
                "encoder_state": encoder.state_dict(),
                "processor_state": processor.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config": vars(args),
            },
            ckpt_path,
        )

        if val_loss < best_val:
            best_val = val_loss
            best_path = run_dir / "best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "encoder_state": encoder.state_dict(),
                    "processor_state": processor.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": vars(args),
                    "best_val_loss": best_val,
                },
                best_path,
            )
            print(f"New best checkpoint saved: {best_path} (val_loss={best_val:.6f})")


if __name__ == "__main__":
    main()
