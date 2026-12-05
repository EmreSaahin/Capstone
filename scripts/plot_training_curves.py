"""Plot training loss and train/test accuracy curves from train_log.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.repro import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training curves from train_log.csv.")
    parser.add_argument("--model", type=str, required=True, choices=["resnet50", "wrn28_10", "vit_small"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config()
    run_id = f"{args.model}_seed{args.seed}"
    csv_path = ROOT / cfg["paths"]["checkpoints_dir"] / run_id / "train_log.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Training log not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Training log is empty: {csv_path}")

    figs_dir = ROOT / cfg["paths"]["results_dir"] / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss (45k)", color="#1F77B4", linewidth=2.0)
    test_valid = df.dropna(subset=["test_loss"])
    if not test_valid.empty:
        axes[0].plot(test_valid["epoch"], test_valid["test_loss"], label="Clean Test Loss (10k)", color="#D62728", marker="o", markersize=4, linewidth=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title(f"{run_id} — Loss Curve", fontweight="bold")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend()

    axes[1].plot(df["epoch"], df["train_acc"] * 100.0, label="Train Accuracy (45k)", color="#1F77B4", linewidth=2.0)
    if not test_valid.empty:
        axes[1].plot(test_valid["epoch"], test_valid["test_acc"] * 100.0, label="Clean Test Accuracy (10k)", color="#2CA02C", marker="o", markersize=4, linewidth=1.8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Top-1 Accuracy (%)")
    axes[1].set_title(f"{run_id} — Accuracy Curve", fontweight="bold")
    axes[1].grid(True, alpha=0.35)
    axes[1].legend()

    plt.tight_layout()
    out_path = figs_dir / f"{run_id}_training_curves.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[DONE] Saved {out_path}")


if __name__ == "__main__":
    main()
