from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import compute_ece, softmax_np
from src.utils.repro import load_config


sns.set_theme(style="whitegrid", context="paper", font_scale=1.35)
plt.rcParams.update({
    "axes.titlesize": 13,
    "axes.labelsize": 12.5,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "legend.fontsize": 10.5,
})


def plot_inversion_heatmaps(df: pd.DataFrame, run_id: str, out_dir: Path, method: str = "ts") -> None:
    sub = df[(df["method"] == method) & (df["severity"] > 0)].copy()
    if sub.empty:
        return

    cat_order = {"noise": 0, "blur": 1, "weather": 2, "digital": 3}
    sub["cat_rank"] = sub["category"].map(cat_order)
    order = sub.drop_duplicates("corruption").sort_values(["cat_rank", "corruption"])["corruption"].tolist()

    for metric_col, conf_col, title_lbl, fname in [
        ("delta_ece", "inversion_ece_confirmed", "ΔECE = ECE(cal) − ECE(raw)", f"{run_id}_{method}_heatmap_delta_ece.png"),
        ("delta_brier", "inversion_brier_confirmed", "ΔBrier = Brier(cal) − Brier(raw)", f"{run_id}_{method}_heatmap_delta_brier.png"),
    ]:
        piv_val = sub.pivot(index="corruption", columns="severity", values=metric_col).loc[order]
        piv_sig = sub.pivot(index="corruption", columns="severity", values=conf_col).loc[order]

        annot = np.empty(piv_val.shape, dtype=object)
        for i in range(piv_val.shape[0]):
            for j in range(piv_val.shape[1]):
                val = piv_val.iloc[i, j]
                star = "*" if bool(piv_sig.iloc[i, j]) else ""
                annot[i, j] = f"{val:+.3f}{star}"

        vmax = max(abs(float(piv_val.values.min())), abs(float(piv_val.values.max())), 0.02)
        fig, ax = plt.subplots(figsize=(8.6, max(5.2, 0.46 * len(order) + 1.6)))
        sns.heatmap(
            piv_val,
            annot=annot,
            fmt="",
            annot_kws={"size": 11, "weight": "semibold"},
            cmap="RdBu_r",
            center=0.0,
            vmin=-vmax,
            vmax=vmax,
            linewidths=0.6,
            cbar_kws={"label": f"{title_lbl}  (Red = Inversion > 0)"},
            ax=ax,
        )
        ax.set_title(
            f"{run_id} — {method.upper()} Calibration Shift Map ({title_lbl})\n"
            "* denotes confirmed inversion (95% paired bootstrap CI_lower > 0)",
            fontsize=12.5,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("Corruption Severity Level", fontsize=12.5, fontweight="bold")
        ax.set_ylabel("CIFAR-10-C Corruption", fontsize=12.5, fontweight="bold")
        ax.tick_params(axis="both", labelsize=11.5)
        plt.tight_layout()
        fig.savefig(out_dir / fname, dpi=300)
        plt.close(fig)


def plot_severity_curves(df: pd.DataFrame, run_id: str, out_dir: Path) -> None:
    methods_to_plot = [
        ("raw", "Raw Softmax", "#333333", "--", "o"),
        ("ts", "Temperature Scaling (TS)", "#D62728", "-", "s"),
        ("ets", "Ensemble TS (ETS)", "#FF7F0E", "-", "^"),
        ("isotonic", "Isotonic (Raw)", "#9467BD", ":", "d"),
        ("isotonic_smooth", "Isotonic (Smoothed)", "#8C564B", ":", "v"),
        ("tg_sac_v3_s_loco", "TG-SAC v3 (S — Ours)", "#1F77B4", "-", "P"),
        ("tg_sac_v3_ent_loco", "TG-SAC v3 (Ent — Ours)", "#17BECF", "-", "X"),
        ("oracle_ts", "Oracle TS (Upper Bound)", "#2CA02C", "-.", "*"),
    ]

    agg = df.groupby(["method", "severity"])[["accuracy", "ece", "brier", "nll"]].mean().reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for ax, col, ylabel in zip(axes, ["ece", "brier", "nll"], ["Expected Calibration Error (ECE ↓)", "Brier Score (↓)", "Negative Log-Likelihood (↓)"]):
        for m_key, label, color, ls, mk in methods_to_plot:
            sub = agg[agg["method"] == m_key].sort_values("severity")
            if sub.empty:
                continue
            ax.plot(sub["severity"], sub[col], label=label, color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=6)
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_xticklabels(["Clean", "S1", "S2", "S3", "S4", "S5"])
        ax.set_xlabel("Distribution Shift Severity")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), frameon=True, fontsize=9.8)
    fig.suptitle(f"{run_id}: Calibration Degradation & TG-SAC v3 (LOCO) Across Shift Severities", y=1.15, fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / f"{run_id}_severity_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_shift_vs_delta_ece(df: pd.DataFrame, meta: dict, run_id: str, out_dir: Path) -> None:
    sub = df[(df["method"] == "ts") & (df["severity"] > 0)].copy()
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    palette = {"noise": "#D62728", "blur": "#1F77B4", "weather": "#2CA02C", "digital": "#FF7F0E"}

    for cat, grp in sub.groupby("category"):
        ax.scatter(
            grp["shift_score_S"],
            grp["delta_ece"],
            s=45 + 22 * grp["severity"],
            alpha=0.85,
            color=palette.get(cat, "#555555"),
            edgecolor="black",
            linewidth=0.6,
            label=cat.capitalize(),
        )

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.4, label="Inversion Threshold (ΔECE = 0)")
    rho_info = meta["spearman_correlations_with_ts_delta_ece"]["shift_score_S"]
    if "cluster_ci_low" in rho_info:
        ci_txt = f"95% Cluster CI: [{rho_info['cluster_ci_low']:+.3f}, {rho_info['cluster_ci_high']:+.3f}]"
    else:
        ci_txt = f"p = {rho_info['p_value']:.2e}"
    ax.set_title(
        f"{run_id}: Shift Score S vs. TS ΔECE\nSpearman ρ = {rho_info['spearman_rho']:+.3f} ({ci_txt})",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xlabel("Normalized Shift Detector Score S = MMD_norm + λ·D_z", fontsize=12.5, fontweight="bold")
    ax.set_ylabel("TS ΔECE = ECE(TS) − ECE(Raw)", fontsize=12.5, fontweight="bold")
    ax.tick_params(axis="both", labelsize=11.5)
    ax.legend(title="Corruption Category", title_fontsize=11.5, fontsize=11, frameon=True)
    plt.tight_layout()
    fig.savefig(out_dir / f"{run_id}_shift_vs_delta_ece.png", dpi=300)
    plt.close(fig)


def plot_reliability_comparison(df: pd.DataFrame, run_id: str, cache_dir: Path, out_dir: Path) -> None:
    sub_ts = df[(df["method"] == "ts") & (df["severity"] == 5)]
    if sub_ts.empty:
        return
    pos = sub_ts[sub_ts["delta_ece"] > 0]
    if not pos.empty:
        target_row = pos.sort_values("delta_ece", ascending=False).iloc[0]
        target_corr = str(target_row["corruption"])
    else:
        sub_raw = df[(df["method"] == "raw") & (df["severity"] == 5)]
        if "gaussian_noise" in set(sub_raw["corruption"]):
            target_corr = "gaussian_noise"
        else:
            target_corr = str(sub_raw.sort_values("ece", ascending=False).iloc[0]["corruption"])
        target_row = sub_ts[sub_ts["corruption"] == target_corr].iloc[0]

    t_id = float(target_row["t_applied"])
    orc_row = df[(df["method"] == "oracle_ts") & (df["corruption"] == target_corr) & (df["severity"] == 5)]
    t_orc = float(orc_row.iloc[0]["t_applied"]) if not orc_row.empty else 1.0
    v3_row = df[(df["method"] == "tg_sac_v3_s_loco") & (df["corruption"] == target_corr) & (df["severity"] == 5)]
    t_v3 = float(v3_row.iloc[0]["t_applied"]) if not v3_row.empty else t_id

    clean_npz = np.load(cache_dir / "clean_test.npz")
    shift_npz = np.load(cache_dir / "cifar10c" / f"{target_corr}_s5.npz")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
    panels = [
        (axes[0], clean_npz, "In-Distribution (Clean Test)", [("Raw", 1.0, "#333333"), ("TS", t_id, "#D62728")]),
        (
            axes[1],
            shift_npz,
            f"Severe Shift ({target_corr}, Severity 5)",
            [("Raw", 1.0, "#333333"), ("TS", t_id, "#D62728"), ("TG-SAC v3 (S)", t_v3, "#1F77B4"), ("Oracle TS", t_orc, "#2CA02C")],
        ),
    ]

    for ax, npz_data, title, entries in panels:
        logits = npz_data["logits"].astype(np.float64)
        labels = npz_data["labels"].astype(np.int64)
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
        for lbl, temp, color in entries:
            probs = softmax_np(logits, temperature=temp)
            ece, binfo = compute_ece(probs, labels, n_bins=15, return_bins=True)
            valid = binfo["bin_counts"] > 0
            ax.plot(
                binfo["bin_confs"][valid],
                binfo["bin_accs"][valid],
                marker="o",
                linewidth=2.0,
                color=color,
                label=f"{lbl} (T={temp:.2f}, ECE={ece:.3f})",
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, fontsize=9)

    fig.suptitle(f"{run_id}: Reliability Diagrams — In-Distribution vs. Severe Shift", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / f"{run_id}_reliability_diagrams.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate calibration inversion & TG-SAC figures.")
    parser.add_argument("--model", type=str, required=True, choices=["resnet50", "wrn28_10", "vit_small"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config()
    run_id = f"{args.model}_seed{args.seed}"
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"
    figs_dir = ROOT / cfg["paths"]["results_dir"] / "figures"
    cache_dir = ROOT / cfg["paths"]["cache_dir"] / run_id
    figs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(tables_dir / f"{run_id}_metrics.csv")
    with open(tables_dir / f"{run_id}_summary.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    plot_inversion_heatmaps(df, run_id, figs_dir, method="ts")
    plot_inversion_heatmaps(df, run_id, figs_dir, method="ets")
    plot_severity_curves(df, run_id, figs_dir)
    plot_shift_vs_delta_ece(df, meta, run_id, figs_dir)
    plot_reliability_comparison(df, run_id, cache_dir, figs_dir)
    print(f"[DONE] Saved all publication figures -> {figs_dir}")


if __name__ == "__main__":
    main()
