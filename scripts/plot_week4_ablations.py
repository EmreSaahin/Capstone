from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.repro import load_config


ARCH_SPECS = [
    ("resnet50", "ResNet-50 (CNN)", "tg_sac_v3_s_loco", "S"),
    ("wrn28_10", "WideResNet-28-10 (Wide CNN)", "tg_sac_v3_s_loco", "S"),
    ("vit_small", "ViT-Small/16 (Transformer)", "tg_sac_v3_ent_loco", "Ent"),
]


def plot_ncal_and_bins(tables_dir: Path, figs_dir: Path) -> None:
    ncal_df = pd.read_csv(tables_dir / "week4_step1_ncal_summary.csv")
    bins_df = pd.read_csv(tables_dir / "week4_step2_bins_summary.csv")
    corr_df = pd.read_csv(tables_dir / "week4_step2_bins_rank_corr.csv")

    fig, axes = plt.subplots(2, 3, figsize=(17.6, 9.2))
    ncal_ticks = [1000, 2000, 5000]
    ncal_x = np.array([0, 1, 2])
    ncal_labels = ["1,000", "2,000", "5,000"]

    for col_idx, (model_key, arch_label, best_v3, v3_tag) in enumerate(ARCH_SPECS):
        ax0 = axes[0, col_idx]
        sub_n = ncal_df[ncal_df["model"] == model_key]

        n_curves = [
            ("TS", "ts", "#D62728", "--", "s", 2.0),
            ("Iso Smooth", "isotonic_smooth", "#8C564B", "-.", "X", 2.1),
            ("Spline", "spline", "#FF7F0E", ":", "D", 2.0),
            (f"TG-SAC v3-{v3_tag} (Ours)", best_v3, "#1F77B4", "-", "o", 2.6),
        ]

        for lbl, m_key, color, ls, mk, lw in n_curves:
            m_df = sub_n[sub_n["method"] == m_key].set_index("n_cal").loc[ncal_ticks]
            y_m = m_df["shift_nll_mean"].to_numpy(dtype=np.float64)
            y_s = m_df["shift_nll_std"].to_numpy(dtype=np.float64)
            ax0.plot(ncal_x, y_m, label=lbl, color=color, linestyle=ls, marker=mk, lw=lw, ms=6.2)
            ax0.fill_between(ncal_x, y_m - y_s, y_m + y_s, color=color, alpha=0.11)

        iso_1k = float(sub_n[(sub_n["method"] == "isotonic_smooth") & (sub_n["n_cal"] == 1000)]["delta_shift_nll_vs_5k"].iloc[0])
        v3_1k = float(sub_n[(sub_n["method"] == best_v3) & (sub_n["n_cal"] == 1000)]["delta_shift_nll_vs_5k"].iloc[0])
        ax0.text(
            0.97,
            0.94,
            f"1k vs 5k ΔNLL:\nIso: {iso_1k:+.3f}\nv3-{v3_tag}: {v3_1k:+.4f}",
            transform=ax0.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.95),
        )

        ax0.set_xticks(ncal_x)
        ax0.set_xticklabels(ncal_labels, fontsize=9.5)
        ax0.set_xlabel("Calibration Set Size ($N_{cal}$)", fontsize=10.0)
        ax0.set_title(arch_label, fontweight="bold", fontsize=12.5)
        if col_idx == 0:
            ax0.set_ylabel("Mean Shifted NLL (↓)", fontweight="bold", fontsize=10.5)
            ax0.legend(loc="center left", fontsize=8.3, frameon=True)
        elif col_idx == 2:
            ax0.legend(loc="center left", fontsize=8.3, frameon=True)
        ax0.grid(True, alpha=0.35)

        ax1 = axes[1, col_idx]
        sub_b = bins_df[bins_df["model"] == model_key].set_index("method")
        bin_methods = [
            ("ts", "TS"),
            ("spline", "Spline"),
            ("isotonic_smooth", "Iso Sm."),
            ("tomani_pert_ts", "Tomani"),
            ("yu_mdts_multi_loco", "Yu Multi"),
            (best_v3, f"v3-{v3_tag}\n(Ours)"),
            ("oracle_ts", "Oracle"),
        ]
        metric_specs = [
            ("ece_10_mean", "ECE-10", "#4C72B0"),
            ("ece_15_mean", "ECE-15", "#1F77B4"),
            ("ece_30_mean", "ECE-30", "#6BAED6"),
            ("adaece_15_mean", "AdaECE-15", "#2CA02C"),
        ]
        x_m = np.arange(len(bin_methods))
        width = 0.19
        for m_idx, (col_m, m_lbl, m_col) in enumerate(metric_specs):
            vals = [float(sub_b.loc[mk, col_m]) for mk, _ in bin_methods]
            offset = (m_idx - 1.5) * width
            ax1.bar(x_m + offset, vals, width=width, label=m_lbl, color=m_col, alpha=0.92, edgecolor="black", linewidth=0.45)

        c_arch = corr_df[corr_df["model"] == model_key].set_index("comparison")
        rho_min = float(c_arch["method_level_spearman"].min())
        sub_rho_min = float(c_arch["subset_level_spearman"].min())
        ax1.text(
            0.97,
            0.94,
            f"Method Rank ρ ≥ {rho_min:.3f}\nSubset Rank ρ ≥ {sub_rho_min:.3f}",
            transform=ax1.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0F8F0", edgecolor="#88B888", alpha=0.95),
        )
        ymax_b = max(float(sub_b.loc[mk, "ece_30_mean"]) for mk, _ in bin_methods)
        ax1.set_ylim(0, ymax_b * 1.24)
        ax1.set_xticks(x_m)
        ax1.set_xticklabels([lbl for _, lbl in bin_methods], fontsize=8.3)
        ax1.set_xlabel("Calibration Method", fontsize=10.0)
        if col_idx == 0:
            ax1.set_ylabel("Mean Shifted ECE (↓)", fontweight="bold", fontsize=10.5)
            ax1.legend(loc="upper left", fontsize=8.0, frameon=True, ncol=2)
        ax1.grid(True, axis="y", alpha=0.35)

    fig.suptitle(
        "Ablation Studies across 9 Models (3-Seed Mean ± Std): Calibration Set Size Robustness ($N_{cal}$) & ECE Binning Invariance",
        fontsize=13.4,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(figs_dir / "week4_ablation_ncal_and_bins.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_streaming_ema(tables_dir: Path, figs_dir: Path) -> None:
    st_df = pd.read_csv(tables_dir / "week4_step3_streaming_summary.csv")
    windows = [32, 64, 128, 256, 512]
    x = np.arange(len(windows))
    x_labels = [str(w) for w in windows]

    fig, axes = plt.subplots(2, 3, figsize=(17.6, 8.8))

    curve_specs = [
        ("ent", "window", "Stateless Mini-Batch (Ent)", "#D62728", "--", "s", 2.0),
        ("msp", "window", "Stateless Mini-Batch (MSP)", "#FF7F0E", ":", "^", 1.9),
        ("ent", "ema", "Online EMA γ=0.2 (Ent)", "#1F77B4", "-", "o", 2.5),
        ("msp", "ema", "Online EMA γ=0.2 (MSP)", "#2CA02C", "-.", "D", 2.1),
    ]

    for col_idx, (model_key, arch_label, _, _) in enumerate(ARCH_SPECS):
        sub = st_df[st_df["model"] == model_key]

        ax0 = axes[0, col_idx]
        ax1 = axes[1, col_idx]

        for sig, mode, lbl, color, ls, mk, lw in curve_specs:
            d = sub[(sub["signal"] == sig) & (sub["mode"] == mode)].set_index("window").loc[windows]
            y_dnll = d["delta_nll_vs_batch"].to_numpy(dtype=np.float64) * 1000.0
            y_jit = d["temp_jitter_std_mean"].to_numpy(dtype=np.float64)
            y_jit_s = d["temp_jitter_std_std"].to_numpy(dtype=np.float64)

            ax0.plot(x, y_dnll, label=lbl, color=color, linestyle=ls, marker=mk, lw=lw, ms=5.8)
            ax1.plot(x, y_jit, label=lbl, color=color, linestyle=ls, marker=mk, lw=lw, ms=5.8)
            ax1.fill_between(x, np.maximum(y_jit - y_jit_s, 0.0), y_jit + y_jit_s, color=color, alpha=0.10)

        ax0.axhline(0.0, color="#333333", linestyle="-", linewidth=1.0, alpha=0.6)
        ax0.set_xticks(x)
        ax0.set_xticklabels(x_labels, fontsize=9.5)
        ax0.set_title(arch_label, fontweight="bold", fontsize=12.5)
        if col_idx == 0:
            ax0.set_ylabel("NLL Overhead vs. Batch (×10⁻³, ↓)", fontweight="bold", fontsize=10.2)
            ax0.legend(loc="upper center", fontsize=8.0, frameon=True)
        ax0.grid(True, alpha=0.35)

        w32_win = float(sub[(sub["signal"] == "ent") & (sub["mode"] == "window") & (sub["window"] == 32)]["delta_nll_vs_batch"].iloc[0]) * 1000.0
        w32_ema = float(sub[(sub["signal"] == "ent") & (sub["mode"] == "ema") & (sub["window"] == 32)]["delta_nll_vs_batch"].iloc[0]) * 1000.0
        ax0.text(
            0.97,
            0.94 if col_idx == 2 else 0.25,
            f"W=32 Ent ΔNLL:\nWin: +{w32_win:.2f}e-3\nEMA: +{w32_ema:.2f}e-3\n0 / 225 Inv",
            transform=ax0.transAxes,
            ha="right",
            va="top" if col_idx == 2 else "bottom",
            fontsize=8.2,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0F6FC", edgecolor="#88AAC8", alpha=0.95),
        )

        j32_win = float(sub[(sub["signal"] == "ent") & (sub["mode"] == "window") & (sub["window"] == 32)]["temp_jitter_std_mean"].iloc[0])
        j32_ema = float(sub[(sub["signal"] == "ent") & (sub["mode"] == "ema") & (sub["window"] == 32)]["temp_jitter_std_mean"].iloc[0])
        red_pct = 100.0 * (1.0 - j32_ema / j32_win)
        ax1.text(
            0.97,
            0.94,
            f"W=32 Jitter Reduction:\n-{red_pct:.0f}% ({j32_win:.3f} → {j32_ema:.3f})",
            transform=ax1.transAxes,
            ha="right",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0F8F0", edgecolor="#88B888", alpha=0.95),
        )

        ax1.set_xticks(x)
        ax1.set_xticklabels(x_labels, fontsize=9.5)
        ax1.set_xlabel("Streaming Mini-Batch Window Size ($W$)", fontsize=10.2)
        if col_idx == 0:
            ax1.set_ylabel("Temperature Jitter std($T_t$) (↓)", fontweight="bold", fontsize=10.2)
        ax1.grid(True, alpha=0.35)

    fig.suptitle(
        "Real-Time Streaming Deployment of Logit-Only TG-SAC v3 across 9 Models: Stateless Mini-Batch vs. Online EMA (γ = 0.2)",
        fontsize=13.4,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(figs_dir / "week4_ablation_streaming_ema.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"
    figs_dir = ROOT / cfg["paths"]["results_dir"] / "figures"

    plot_ncal_and_bins(tables_dir, figs_dir)
    plot_streaming_ema(tables_dir, figs_dir)
    print("[DONE] Saved week4_ablation_ncal_and_bins.png and week4_ablation_streaming_ema.png (300 DPI)")


if __name__ == "__main__":
    main()
