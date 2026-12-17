from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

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
SEEDS = [42, 43, 44]


def load_all_subset_metrics(tables_dir: Path) -> Dict[str, pd.DataFrame]:
    core_frames = []
    for model_key, _, _, _ in ARCH_SPECS:
        for seed in SEEDS:
            core_frames.append(pd.read_csv(tables_dir / f"{model_key}_seed{seed}_metrics.csv"))
    core_df = pd.concat(core_frames, ignore_index=True)

    return {
        "core": core_df,
        "spline": pd.read_csv(tables_dir / "week3_step1_spline_metrics.csv"),
        "tomani": pd.read_csv(tables_dir / "week3_step2_tomani_metrics.csv"),
        "yu": pd.read_csv(tables_dir / "week3_step3_yu_metrics.csv"),
        "split_oracle": pd.read_csv(tables_dir / "week3_step4_split_oracle_metrics.csv"),
        "ensemble": pd.read_csv(tables_dir / "deep_ensemble_metrics.csv"),
    }


def compute_max_and_clean_inv(df: pd.DataFrame, model_key: str, method: str) -> Dict[str, Any]:
    sub = df[(df["model"] == model_key) & (df["method"] == method)]
    shift = sub[sub["severity"] > 0]
    clean = sub[sub["severity"] == 0]
    return {
        "max_shift_ece": round(float(shift["ece"].max()), 5),
        "p95_shift_ece": round(float(shift["ece"].quantile(0.95)), 5),
        "clean_ece_inv": int(clean["inversion_ece_confirmed"].sum()),
    }


def build_unified_summary(tables_dir: Path, raw_dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    ms_df = pd.read_csv(tables_dir / "multiseed_9model_summary.csv")
    sp_df = pd.read_csv(tables_dir / "week3_step1_spline_summary.csv")
    tm_df = pd.read_csv(tables_dir / "week3_step2_tomani_summary.csv")
    yu_df = pd.read_csv(tables_dir / "week3_step3_yu_summary.csv")
    so_df = pd.read_csv(tables_dir / "week3_step4_split_oracle_summary.csv")
    en_df = pd.read_csv(tables_dir / "deep_ensemble_summary.csv")

    method_specs = [
        ("core", ms_df, "raw", "Uncalibrated", "Raw (1x)"),
        ("core", ms_df, "ts", "Static Clean", "TS"),
        ("core", ms_df, "ets", "Static Clean", "ETS"),
        ("core", ms_df, "isotonic_smooth", "Static Clean", "Iso Smooth"),
        ("spline", sp_df, "spline", "Static Clean", "Spline (ICLR'21)"),
        ("tomani", tm_df, "tomani_pert_ts", "Static Perturbed", "Tomani (CVPR'21)"),
        ("yu", yu_df, "yu_linear_s_loco", "Dynamic LOCO", "Yu Lin-S (NeurIPS'22)"),
        ("yu", yu_df, "yu_mdts_multi_loco", "Dynamic LOCO", "Yu Multi-5D (NeurIPS'22)"),
        ("core", ms_df, "tg_sac_v3_s_loco", "Proposed LOCO", "TG-SAC v3 (S)"),
        ("core", ms_df, "tg_sac_v3_ent_loco", "Proposed LOCO", "TG-SAC v3 (Ent)"),
        ("ensemble", en_df, "ens_raw", "Ensemble 3x", "Deep Ens Raw (3x)"),
        ("ensemble", en_df, "ens_member_ts", "Ensemble 3x", "Deep Ens + TS (3x)"),
        ("ensemble", en_df, "ens_v3_s_loco", "Ensemble 3x", "Deep Ens + v3-S (3x)"),
        ("split_oracle", so_df, "split_oracle_ts", "Upper Bound", "Split Oracle (50/50)"),
        ("core", ms_df, "oracle_ts", "Upper Bound", "Oracle TS (Full)"),
    ]

    rows: List[Dict[str, Any]] = []
    for model_key, arch_label, _, _ in ARCH_SPECS:
        for src_key, summ_df, m_key, family, disp_name in method_specs:
            r = summ_df[(summ_df["model"] == model_key) & (summ_df["method"] == m_key)].iloc[0]
            tail = compute_max_and_clean_inv(raw_dfs[src_key], model_key, m_key)

            if src_key == "ensemble":
                rows.append({
                    "model": model_key,
                    "architecture": arch_label,
                    "family": family,
                    "method": m_key,
                    "display_name": disp_name,
                    "clean_ece_mean": round(float(r["clean_ece"]), 5),
                    "clean_ece_std": 0.0,
                    "shift_ece_mean": round(float(r["shift_ece"]), 5),
                    "shift_ece_std": 0.0,
                    "s5_ece_mean": round(float(r["s5_ece"]), 5),
                    "s5_ece_std": 0.0,
                    "max_shift_ece": tail["max_shift_ece"],
                    "p95_shift_ece": tail["p95_shift_ece"],
                    "shift_brier_mean": round(float(r["shift_brier"]), 5),
                    "shift_brier_std": 0.0,
                    "shift_nll_mean": round(float(r["shift_nll"]), 5),
                    "shift_nll_std": 0.0,
                    "s5_nll_mean": round(float(r["s5_nll"]), 5),
                    "shift_auroc_mean": round(float(r["shift_auroc"]), 5),
                    "clean_ece_inv": tail["clean_ece_inv"],
                    "total_ece_inv": int(r["confirmed_ece_inv"]),
                    "total_brier_inv": int(r["confirmed_brier_inv"]),
                    "total_nll_inv": int(r["confirmed_nll_inv"]),
                    "n_subsets_denom": 75,
                })
            else:
                rows.append({
                    "model": model_key,
                    "architecture": arch_label,
                    "family": family,
                    "method": m_key,
                    "display_name": disp_name,
                    "clean_ece_mean": round(float(r["clean_ece_mean"]), 5),
                    "clean_ece_std": round(float(r["clean_ece_std"]), 5),
                    "shift_ece_mean": round(float(r["shift_ece_mean"]), 5),
                    "shift_ece_std": round(float(r["shift_ece_std"]), 5),
                    "s5_ece_mean": round(float(r["s5_ece_mean"]), 5),
                    "s5_ece_std": round(float(r["s5_ece_std"]), 5),
                    "max_shift_ece": tail["max_shift_ece"],
                    "p95_shift_ece": tail["p95_shift_ece"],
                    "shift_brier_mean": round(float(r["shift_brier_mean"]), 5),
                    "shift_brier_std": round(float(r["shift_brier_std"]), 5),
                    "shift_nll_mean": round(float(r["shift_nll_mean"]), 5),
                    "shift_nll_std": round(float(r["shift_nll_std"]), 5),
                    "s5_nll_mean": round(float(r["s5_nll_mean"]), 5),
                    "shift_auroc_mean": round(float(r["shift_auroc_mean"]), 5),
                    "clean_ece_inv": tail["clean_ece_inv"],
                    "total_ece_inv": int(r["total_ece_inv_225"]),
                    "total_brier_inv": int(r["total_brier_inv_225"]),
                    "total_nll_inv": int(r["total_nll_inv_225"]),
                    "n_subsets_denom": 225,
                })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(tables_dir / "week3_baselines_summary.csv", index=False)
    return out_df


def plot_baselines_comparison(summary_df: pd.DataFrame, figs_dir: Path) -> None:
    bar_methods = [
        ("raw", "Raw", "#555555"),
        ("ts", "TS", "#D62728"),
        ("spline", "Spline\nICLR'21", "#FF7F0E"),
        ("tomani_pert_ts", "Tomani\nCVPR'21", "#9467BD"),
        ("yu_linear_s_loco", "Yu Lin-S\nNeurIPS'22", "#8C564B"),
        ("yu_mdts_multi_loco", "Yu Multi\nNeurIPS'22", "#C49C94"),
        ("tg_sac_v3_s_loco", "TG-SAC\nv3-S", "#1F77B4"),
        ("tg_sac_v3_ent_loco", "TG-SAC\nv3-Ent", "#17BECF"),
        ("split_oracle_ts", "Split\nOracle", "#2CA02C"),
        ("oracle_ts", "Oracle\nTS", "#98DF8A"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18.4, 9.0))
    x = np.arange(len(bar_methods))
    colors = [c for _, _, c in bar_methods]

    for col_idx, (model_key, arch_label, _, _) in enumerate(ARCH_SPECS):
        sub = summary_df[summary_df["model"] == model_key].set_index("method")

        for row_idx, (metric_key, ylabel) in enumerate([
            ("shift_ece", "Mean Shifted ECE (↓)"),
            ("shift_nll", "Mean Shifted NLL (↓)"),
        ]):
            ax = axes[row_idx, col_idx]
            means = [float(sub.loc[m, f"{metric_key}_mean"]) for m, _, _ in bar_methods]
            stds = [float(sub.loc[m, f"{metric_key}_std"]) for m, _, _ in bar_methods]
            invs = [int(sub.loc[m, "total_ece_inv"]) for m, _, _ in bar_methods]

            bars = ax.bar(x, means, yerr=stds, capsize=3.2, color=colors, alpha=0.92, edgecolor="black", linewidth=0.55)
            ymax = max(m + s for m, s in zip(means, stds))
            ax.set_ylim(0, ymax * 1.32)

            for idx, (bar, mean_v, std_v, inv_v) in enumerate(zip(bars, means, stds, invs)):
                top_y = mean_v + std_v + ymax * 0.025
                if row_idx == 0 and inv_v > 0:
                    txt = f"{mean_v:.3f}\n({inv_v} inv)"
                    txt_color = "#B00020"
                else:
                    txt = f"{mean_v:.3f}"
                    txt_color = "#111111"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    top_y,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    color=txt_color,
                    rotation=90 if (row_idx == 1 or inv_v == 0) else 0,
                )

            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl, _ in bar_methods], fontsize=6.7)
            if col_idx == 0:
                ax.set_ylabel(ylabel, fontweight="bold", fontsize=10.5)
            if row_idx == 0:
                ax.set_title(arch_label, fontweight="bold", fontsize=12.5)
            ax.grid(True, axis="y", alpha=0.35)

    fig.suptitle(
        "Literature Baselines vs. Proposed TG-SAC v3 across 9 Models (3-Seed Mean ± Std, 75 CIFAR-10-C Subsets)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(figs_dir / "week3_baselines_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_severity_comparison(raw_dfs: Dict[str, pd.DataFrame], figs_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 8.8))
    sev_ticks = [0, 1, 2, 3, 4, 5]
    sev_labels = ["Clean", "S1", "S2", "S3", "S4", "S5"]

    for col_idx, (model_key, arch_label, best_v3, v3_tag) in enumerate(ARCH_SPECS):
        core_m = raw_dfs["core"][raw_dfs["core"]["model"] == model_key]
        spline_m = raw_dfs["spline"][raw_dfs["spline"]["model"] == model_key]
        tomani_m = raw_dfs["tomani"][raw_dfs["tomani"]["model"] == model_key]
        yu_m = raw_dfs["yu"][raw_dfs["yu"]["model"] == model_key]
        split_m = raw_dfs["split_oracle"][raw_dfs["split_oracle"]["model"] == model_key]

        curves = [
            ("TS (Static Clean)", core_m[core_m["method"] == "ts"], "#D62728", "--", "s", 1.9),
            ("Spline (ICLR'21)", spline_m[spline_m["method"] == "spline"], "#FF7F0E", ":", "D", 1.9),
            ("Tomani (CVPR'21)", tomani_m[tomani_m["method"] == "tomani_pert_ts"], "#9467BD", "-.", "v", 2.0),
            ("Yu Multi-5D (NeurIPS'22)", yu_m[yu_m["method"] == "yu_mdts_multi_loco"], "#8C564B", "--", "^", 1.9),
            (f"TG-SAC v3-{v3_tag} (Ours)", core_m[core_m["method"] == best_v3], "#1F77B4", "-", "o", 2.5),
            ("Split Oracle (50/50)", split_m[split_m["method"] == "split_oracle_ts"], "#2CA02C", ":", "P", 2.0),
        ]

        for row_idx, (metric, ylabel) in enumerate([
            ("ece", "Expected Calibration Error (↓)"),
            ("nll", "Negative Log-Likelihood (↓)"),
        ]):
            ax = axes[row_idx, col_idx]
            for c_lbl, sub_df, color, ls, mk, lw in curves:
                per_seed_sev = sub_df.groupby(["seed", "severity"])[metric].mean().reset_index()
                agg = per_seed_sev.groupby("severity")[metric].agg(["mean", "std"]).reset_index()
                y_m = agg["mean"].to_numpy(dtype=np.float64)
                y_s = agg["std"].to_numpy(dtype=np.float64)
                ax.plot(agg["severity"], y_m, label=c_lbl, color=color, linestyle=ls, marker=mk, lw=lw, ms=5.5)
                ax.fill_between(agg["severity"], y_m - y_s, y_m + y_s, color=color, alpha=0.11)

            ax.set_xticks(sev_ticks)
            ax.set_xticklabels(sev_labels)
            if row_idx == 1:
                ax.set_xlabel("Distribution Shift Severity", fontsize=10.5)
            if col_idx == 0:
                ax.set_ylabel(ylabel, fontweight="bold", fontsize=10.5)
            if row_idx == 0:
                ax.set_title(arch_label, fontweight="bold", fontsize=12.5)
            ax.grid(True, alpha=0.35)
            if row_idx == 1 and col_idx == 0:
                ax.legend(loc="upper left", fontsize=8.3, frameon=True, ncol=1)
            elif row_idx == 1 and col_idx == 2:
                ax.legend(loc="upper left", fontsize=8.3, frameon=True, ncol=1)

    fig.suptitle(
        "Calibration Trajectory Across Shift Severity (Clean → S5): Static Trade-Off vs. Dynamic Shift-Adaptive Methods (3-Seed Mean ± Std)",
        fontsize=13.3,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(figs_dir / "week3_severity_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"
    figs_dir = ROOT / cfg["paths"]["results_dir"] / "figures"

    raw_dfs = load_all_subset_metrics(tables_dir)
    summary_df = build_unified_summary(tables_dir, raw_dfs)
    plot_baselines_comparison(summary_df, figs_dir)
    plot_severity_comparison(raw_dfs, figs_dir)

    print("=== WEEK 3 UNIFIED 9-MODEL SYNTHESIS TABLE ===")
    print(
        summary_df[
            [
                "model",
                "display_name",
                "clean_ece_mean",
                "shift_ece_mean",
                "s5_ece_mean",
                "max_shift_ece",
                "shift_nll_mean",
                "total_ece_inv",
                "n_subsets_denom",
            ]
        ].to_string(index=False)
    )
    print("\n[DONE] Saved week3_baselines_summary.csv, week3_baselines_comparison.png, week3_severity_comparison.png")


if __name__ == "__main__":
    main()
