"""Create processor normalization stats from target stats.

This writes a file with keys `mean` and `std` so the processor code (which
expects those keys) uses the target normalization.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("data/normalization_stats.npz"),
        help="Source stats file with input/target mean/std",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processor_normalization_stats.npz"),
        help="Output stats file with mean/std for processor",
    )
    args = parser.parse_args()

    data = np.load(args.src)
    if "target_mean" not in data or "target_std" not in data:
        raise ValueError("Source stats file missing target_mean/target_std")

    mean = data["target_mean"].astype(np.float32)
    std = data["target_std"].astype(np.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, mean=mean, std=std)
    print(f"Wrote processor stats to {args.out}")
    print("mean:", mean)
    print("std:", std)


if __name__ == "__main__":
    main()
