"""Compute per-variable mean/std for global training normalization.

Assumes each file contains:
  inputs: (H, W, 3) for [MSLP, T2M, TCWV]
  targets: (H, W, 2) for [Z500, T850]

Stats are computed across all pixels and timesteps using a streaming algorithm.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np


def _load_inputs_targets(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    if path.suffix != ".npz":
        raise ValueError("Expected .npz files with inputs/targets")
    with np.load(path) as data:
        if "inputs" not in data or "targets" not in data:
            raise ValueError(f"Expected 'inputs' and 'targets' in {path}")
        return data["inputs"], data["targets"]


def _update_running_stats(
    mean: np.ndarray,
    m2: np.ndarray,
    count: int,
    batch: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Update running mean/M2 with a batch of shape (N, C)."""
    batch = batch.astype(np.float64)
    count_b = batch.shape[0]
    mean_b = batch.mean(axis=0)
    m2_b = ((batch - mean_b) ** 2).sum(axis=0)

    if count == 0:
        return mean_b, m2_b, count_b

    count_new = count + count_b
    delta = mean_b - mean
    mean_new = mean + delta * (count_b / count_new)
    m2_new = m2 + m2_b + (delta ** 2) * (count * count_b / count_new)
    return mean_new, m2_new, count_new


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, default=Path("data/train_global"))
    parser.add_argument("--suffix", type=str, default=".npz")
    parser.add_argument(
        "--out-path",
        type=Path,
        default=Path("data/encoder_normalization_stats_global.npz"),
    )
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()

    files = sorted([p for p in args.train_dir.iterdir() if p.suffix == args.suffix])
    if args.max_files is not None:
        files = files[: args.max_files]
    if not files:
        raise ValueError(f"No files found in {args.train_dir} with suffix {args.suffix}")

    in_mean = np.zeros(3, dtype=np.float64)
    in_m2 = np.zeros(3, dtype=np.float64)
    in_count = 0
    tgt_mean = np.zeros(2, dtype=np.float64)
    tgt_m2 = np.zeros(2, dtype=np.float64)
    tgt_count = 0

    for i, path in enumerate(files, start=1):
        inputs, targets = _load_inputs_targets(path)
        if inputs.ndim != 3 or inputs.shape[-1] != 3:
            raise ValueError(f"Expected (H, W, 3) inputs in {path}, got {inputs.shape}")
        if targets.ndim != 3 or targets.shape[-1] != 2:
            raise ValueError(f"Expected (H, W, 2) targets in {path}, got {targets.shape}")

        in_batch = inputs.reshape(-1, 3)
        tgt_batch = targets.reshape(-1, 2)

        in_mean, in_m2, in_count = _update_running_stats(in_mean, in_m2, in_count, in_batch)
        tgt_mean, tgt_m2, tgt_count = _update_running_stats(tgt_mean, tgt_m2, tgt_count, tgt_batch)
        if i % 100 == 0:
            print(f"Processed {i}/{len(files)} files")

    in_std = np.sqrt(in_m2 / in_count)
    tgt_std = np.sqrt(tgt_m2 / tgt_count)
    out_path = args.out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        input_mean=in_mean.astype(np.float32),
        input_std=in_std.astype(np.float32),
        target_mean=tgt_mean.astype(np.float32),
        target_std=tgt_std.astype(np.float32),
        input_count=in_count,
        target_count=tgt_count,
    )
    print("Saved stats to", out_path)
    print("input_mean:", in_mean)
    print("input_std:", in_std)
    print("target_mean:", tgt_mean)
    print("target_std:", tgt_std)


if __name__ == "__main__":
    main()
