"""Plot encoder training curves and density summary.

Uses seaborn styling. Outputs PNGs into runs/encoder/plots/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _ensure_out_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def plot_training_curves(log_path: Path, out_dir: Path) -> None:
    df = pd.read_csv(log_path)
    sns.set_theme(style="whitegrid")

    # Loss
    plt.figure(figsize=(8, 4))
    sns.lineplot(data=df, x="epoch", y="train_loss", label="train_loss")
    sns.lineplot(data=df, x="epoch", y="val_loss", label="val_loss")
    plt.title("Encoder Loss")
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=150)
    plt.close()

    # RMSE
    plt.figure(figsize=(8, 4))
    sns.lineplot(data=df, x="epoch", y="train_rmse", label="train_rmse")
    sns.lineplot(data=df, x="epoch", y="val_rmse", label="val_rmse")
    plt.title("Encoder RMSE")
    plt.tight_layout()
    plt.savefig(out_dir / "rmse_curve.png", dpi=150)
    plt.close()

    # Effective density (overall)
    if "train_eff_density_overall" in df.columns:
        plt.figure(figsize=(8, 4))
        sns.lineplot(data=df, x="epoch", y="train_eff_density_overall", label="train")
        sns.lineplot(data=df, x="epoch", y="val_eff_density_overall", label="val")
        plt.title("Effective Observed Density (Overall)")
        plt.tight_layout()
        plt.savefig(out_dir / "eff_density_overall.png", dpi=150)
        plt.close()

    # Effective density per variable
    per_var_cols = [
        "train_eff_density_mslp",
        "train_eff_density_t2m",
        "train_eff_density_tcwv",
        "val_eff_density_mslp",
        "val_eff_density_t2m",
        "val_eff_density_tcwv",
    ]
    if all(col in df.columns for col in per_var_cols):
        plt.figure(figsize=(8, 4))
        sns.lineplot(data=df, x="epoch", y="train_eff_density_mslp", label="train_mslp")
        sns.lineplot(data=df, x="epoch", y="train_eff_density_t2m", label="train_t2m")
        sns.lineplot(data=df, x="epoch", y="train_eff_density_tcwv", label="train_tcwv")
        plt.title("Train Effective Density per Variable")
        plt.tight_layout()
        plt.savefig(out_dir / "eff_density_train_per_var.png", dpi=150)
        plt.close()

        plt.figure(figsize=(8, 4))
        sns.lineplot(data=df, x="epoch", y="val_eff_density_mslp", label="val_mslp")
        sns.lineplot(data=df, x="epoch", y="val_eff_density_t2m", label="val_t2m")
        sns.lineplot(data=df, x="epoch", y="val_eff_density_tcwv", label="val_tcwv")
        plt.title("Val Effective Density per Variable")
        plt.tight_layout()
        plt.savefig(out_dir / "eff_density_val_per_var.png", dpi=150)
        plt.close()


def plot_density_summary(summary_path: Path, out_dir: Path) -> None:
    if not summary_path.exists():
        print(f"Density summary not found at {summary_path}, skipping.")
        return

    with summary_path.open() as f:
        summary = json.load(f)

    rows = []
    for name, vals in summary["results"].items():
        rows.append(
            {
                "regime": name,
                "rmse": vals["rmse"],
                "effective_density": vals["effective_density"],
                "expected_effective": vals["expected_effective_density"],
                "target_density": summary["densities"][name],
            }
        )

    df = pd.DataFrame(rows)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(6, 4))
    sns.barplot(data=df, x="regime", y="rmse")
    plt.title("Val RMSE by Density Regime")
    plt.tight_layout()
    plt.savefig(out_dir / "rmse_by_density.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.barplot(data=df, x="regime", y="effective_density", label="effective")
    sns.scatterplot(data=df, x="regime", y="target_density", color="red", label="target")
    sns.scatterplot(data=df, x="regime", y="expected_effective", color="orange", label="expected")
    plt.title("Observed Density by Regime")
    plt.tight_layout()
    plt.savefig(out_dir / "density_by_regime.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-path", type=Path, default=Path("runs/encoder_europe/train_log.csv"))
    parser.add_argument("--summary-path", type=Path, default=Path("runs/encoder_europe/density_summary.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/encoder_europe/plots"))
    args = parser.parse_args()

    _ensure_out_dir(args.out_dir)
    plot_training_curves(args.log_path, args.out_dir)
    plot_density_summary(args.summary_path, args.out_dir)
    print(f"Saved plots to {args.out_dir}")


if __name__ == "__main__":
    main()
