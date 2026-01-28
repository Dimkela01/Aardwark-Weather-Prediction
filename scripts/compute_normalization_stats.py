"""Compute per-variable mean/std for training normalization.

Assumes each file contains a grid array with shape (H, W, C=2) in key "x"
(if .npz) or as the full array (if .npy). The stats are computed across all
pixels and timesteps using a streaming algorithm.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np


def _load_array(path: Path) -> np.ndarray:
    if path.suffix == ".npz":
        with np.load(path) as data:
            if "x" in data:
                return data["x"]
            if len(data.files) == 0:
                raise ValueError(f"Empty npz archive: {path}")
            return data[data.files[0]]
    return np.load(path)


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
    parser.add_argument("--train-dir", type=Path, default=Path("data/train"))
    parser.add_argument("--suffix", type=str, default=".npz")
    parser.add_argument("--out-path", type=Path, default=Path("data/normalization_stats.npz"))
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()

    files = sorted([p for p in args.train_dir.iterdir() if p.suffix == args.suffix])
    if args.max_files is not None:
        files = files[: args.max_files]
    if not files:
        raise ValueError(f"No files found in {args.train_dir} with suffix {args.suffix}")

    mean = np.zeros(2, dtype=np.float64)
    m2 = np.zeros(2, dtype=np.float64)
    count = 0

    for i, path in enumerate(files, start=1):
        arr = _load_array(path)
        if arr.ndim != 3 or arr.shape[-1] != 2:
            raise ValueError(f"Expected (H, W, 2) array in {path}, got {arr.shape}")
        batch = arr.reshape(-1, 2)
        mean, m2, count = _update_running_stats(mean, m2, count, batch)
        if i % 100 == 0:
            print(f"Processed {i}/{len(files)} files")

    std = np.sqrt(m2 / count)
    out_path = args.out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, mean=mean.astype(np.float32), std=std.astype(np.float32), count=count)
    print("Saved stats to", out_path)
    print("mean:", mean)
    print("std:", std)


if __name__ == "__main__":
    main()
