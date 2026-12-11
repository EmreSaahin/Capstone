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

from src.utils.repro import load_config


sns.set_theme(style="whitegrid", context="paper", font_scale=1.22)
plt.rcParams.update({
    "axes.titlesize": 12.2,
    "axes.labelsize": 11.2,
    "xtick.labelsize": 10.2,
    "ytick.labelsize": 10.2,
    "legend.fontsize": 9.3,
})

ARCH_SPECS = [
    ("resnet50", "ResNet-50 (CNN)", "#D62728", "o"),
    ("wrn28_10", "WideResNet-28-10 (Wide CNN)", "#1F77B4", "s"),
    ("vit_small", "ViT-Small/16 (Transformer)", "#2CA02C", "^"),
]


def load_runs(tables_dir: Path, seed: int) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    dfs: dict[str, pd.DataFrame] = {}
    metas: dict[str, dict] = {}
    for key, _, _, _ in ARCH_SPECS:
        run_id = f"{key}_seed{seed}"
        dfs[key] = pd.read_csv(tables_dir / f"{run_id}_metrics.csv")
        with open(tables_dir / f"{run_id}_summary.json", "r", encoding="utf-8") as f:
            metas[key] = json.load(f)
    return dfs, metas


def build_summary_tables(
    dfs: dict[str, pd.DataFrame],
    metas: dict[str, dict],
    tables_dir: Path,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    method_order = [
        "raw",
        "ts",
        "ets",
        "isotonic",
        "isotonic_smooth",
        "tg_sac_loco",
        "tg_sac_dual_loco",
        "tg_sac_v3_s_loco",
        "tg_sac_v3_ent_loco",
        "tg_sac_v3_msp_loco",
        "oracle_ts",
    ]
    detail_rows = []
    overview_rows = []

    for key, label, _, _ in ARCH_SPECS:
        df = dfs[key]
        meta = metas[key]
        clean = df[df["severity"] == 0]
        shift = df[df["severity"] > 0]
        s5 = df[df["severity"] == 5]

        raw_shift = shift[shift["method"] == "raw"].set_index(["corruption", "severity"])
        raw_clean = clean[clean["method"] == "raw"].iloc[0]
        raw_s5 = s5[s5["method"] == "raw"]

        for m in method_order:
            c_sub = clean[clean["method"] == m]
            if c_sub.empty:
                continue
            c_row = c_sub.iloc[0]
            m_shift = shift[shift["method"] == m].set_index(["corruption", "severity"])
            m_s5 = s5[s5["method"] == m]
            dnll = m_shift["nll"] - raw_shift["nll"]
            detail_rows.append({
                "model": key,
                "architecture": label,
                "method": m,
                "clean_acc": round(float(c_row["accuracy"]), 5),
                "s5_mean_acc": round(float(m_s5["accuracy"].mean()), 5),
                "clean_ece": round(float(c_row["ece"]), 5),
                "shift_mean_ece": round(float(m_shift["ece"].mean()), 5),
                "s5_mean_ece": round(float(m_s5["ece"].mean()), 5),
                "shift_mean_brier": round(float(m_shift["brier"].mean()), 5),
                "shift_mean_nll": round(float(m_shift["nll"].mean()), 5),
                "s5_mean_nll": round(float(m_s5["nll"].mean()), 5),
                "shift_mean_auroc": round(float(m_shift["miscls_auroc"].mean()), 5),
                "confirmed_ece_inv": int(m_shift["inversion_ece_confirmed"].sum()),
                "confirmed_brier_inv": int(m_shift["inversion_brier_confirmed"].sum()),
                "confirmed_nll_inv": int(m_shift["inversion_nll_confirmed"].sum()),
                "max_delta_nll": round(float(dnll.max()), 5),
            })

        sp = meta["spearman_correlations_with_ts_delta_ece"]
        iso_diag = meta.get("isotonic_nll_diagnostic", {})
        overview_rows.append({
            "model": key,
            "architecture": label,
            "clean_acc_pct": round(float(raw_clean["accuracy"]) * 100.0, 2),
            "s5_acc_pct": round(float(raw_s5["accuracy"].mean()) * 100.0, 2),
            "t_id": round(float(meta["ts_temperature_5k"]), 4),
            "raw_shift_ece": round(float(shift[shift["method"] == "raw"]["ece"].mean()), 4),
            "ts_shift_ece": round(float(shift[shift["method"] == "ts"]["ece"].mean()), 4),
            "ets_shift_ece": round(float(shift[shift["method"] == "ets"]["ece"].mean()), 4),
            "iso_smooth_shift_ece": round(float(shift[shift["method"] == "isotonic_smooth"]["ece"].mean()), 4),
            "v3_s_shift_ece": round(float(shift[shift["method"] == "tg_sac_v3_s_loco"]["ece"].mean()), 4),
            "v3_ent_shift_ece": round(float(shift[shift["method"] == "tg_sac_v3_ent_loco"]["ece"].mean()), 4),
            "v3_msp_shift_ece": round(float(shift[shift["method"] == "tg_sac_v3_msp_loco"]["ece"].mean()), 4),
            "oracle_shift_ece": round(float(shift[shift["method"] == "oracle_ts"]["ece"].mean()), 4),
            "v3_s_shift_nll": round(float(shift[shift["method"] == "tg_sac_v3_s_loco"]["nll"].mean()), 4),
            "ts_shift_nll": round(float(shift[shift["method"] == "ts"]["nll"].mean()), 4),
            "iso_smooth_worse_ts_nll_75": int(iso_diag.get("smoothed_worse_than_ts_nll_ci95", -1)),
            "v3_s_ece_inv_75": int(shift[shift["method"] == "tg_sac_v3_s_loco"]["inversion_ece_confirmed"].sum()),
            "spearman_S": round(float(sp["shift_score_S"]["spearman_rho"]), 4),
            "spearman_S_ci_lo": round(float(sp["shift_score_S"]["cluster_ci_low"]), 4),
            "spearman_S_ci_hi": round(float(sp["shift_score_S"]["cluster_ci_high"]), 4),
            "spearman_ent": round(float(sp["fallback_ent_drift"]["spearman_rho"]), 4),
        })

    detail_df = pd.DataFrame(detail_rows)
    overview_df = pd.DataFrame(overview_rows)
    detail_df.to_csv(tables_dir / f"cross_arch_seed{seed}_summary.csv", index=False)
    overview_df.to_csv(tables_dir / f"cross_arch_seed{seed}_overview.csv", index=False)
    return detail_df, overview_df


def plot_robustness_and_calibration(dfs: dict[str, pd.DataFrame], figs_dir: Path, seed: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))
    sev_ticks = [0, 1, 2, 3, 4, 5]
    sev_labels = ["Clean", "S1", "S2", "S3", "S4", "S5"]

    for key, label, color, mk in ARCH_SPECS:
        df = dfs[key]
        raw_agg = df[df["method"] == "raw"].groupby("severity")[["accuracy", "ece"]].mean().reset_index()
        v3_agg = df[df["method"] == "tg_sac_v3_s_loco"].groupby("severity")[["ece"]].mean().reset_index()

        axes[0].plot(
            raw_agg["severity"],
            raw_agg["accuracy"] * 100.0,
            label=label,
            color=color,
            marker=mk,
            linewidth=2.3,
            markersize=6.5,
        )
        axes[1].plot(
            raw_agg["severity"],
            raw_agg["ece"],
            label=f"{label.split(' ')[0]} — Raw",
            color=color,
            linestyle="--",
            marker=mk,
            linewidth=1.8,
            markersize=5.2,
            alpha=0.55,
        )
        axes[1].plot(
            v3_agg["severity"],
            v3_agg["ece"],
            label=f"{label.split(' ')[0]} — TG-SAC v3 (S)",
            color=color,
            linestyle="-",
            marker=mk,
            linewidth=2.4,
            markersize=6.5,
        )

    axes[0].set_title("A. OOD Accuracy Retention", fontweight="bold")
    axes[0].set_xticks(sev_ticks)
    axes[0].set_xticklabels(sev_labels)
    axes[0].set_xlabel("Distribution Shift Severity")
    axes[0].set_ylabel("Top-1 Accuracy (%)")
    axes[0].set_ylim(50, 101)
    axes[0].legend(loc="lower left", frameon=True)
    axes[0].grid(True, alpha=0.35)

    axes[1].set_title("B. Raw vs. TG-SAC v3 (LOCO) ECE", fontweight="bold")
    axes[1].set_xticks(sev_ticks)
    axes[1].set_xticklabels(sev_labels)
    axes[1].set_xlabel("Distribution Shift Severity")
    axes[1].set_ylabel("Expected Calibration Error (ECE ↓)")
    axes[1].legend(loc="upper left", frameon=True, fontsize=8.5)
    axes[1].grid(True, alpha=0.35)

    bar_methods = [
        ("raw", "Raw"),
        ("ts", "TS"),
        ("ets", "ETS"),
        ("isotonic_smooth", "Iso\nSmooth"),
        ("tg_sac_v3_s_loco", "TG-SAC\nv3 (S)"),
        ("tg_sac_v3_ent_loco", "TG-SAC\nv3 (Ent)"),
        ("oracle_ts", "Oracle\nTS"),
    ]
    x = np.arange(len(bar_methods))
    width = 0.25
    for idx, (key, label, color, _) in enumerate(ARCH_SPECS):
        shift = dfs[key][dfs[key]["severity"] > 0]
        vals = [float(shift[shift["method"] == m]["ece"].mean()) for m, _ in bar_methods]
        bars = axes[2].bar(
            x + (idx - 1) * width,
            vals,
            width=width,
            label=label.split(" ")[0],
            color=color,
            alpha=0.88,
            edgecolor="black",
            linewidth=0.5,
        )
        for bar, val in zip(bars, vals):
            axes[2].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.003,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                rotation=90,
            )

    axes[2].set_title("C. Mean Shifted ECE (75 Subsets)", fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([lbl for _, lbl in bar_methods], fontsize=8.8)
    axes[2].set_ylabel("Mean ECE across 75 Subsets (↓)")
    axes[2].set_ylim(0, 0.215)
    axes[2].legend(loc="upper right", frameon=True)
    axes[2].grid(True, axis="y", alpha=0.35)

    fig.suptitle(
        f"Cross-Architecture Comparison (Seed {seed}): OOD Robustness & Bidirectional TG-SAC v3 (Strict LOCO-CV)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(figs_dir / f"cross_arch_seed{seed}_robustness_and_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ece_nll_divergence(dfs: dict[str, pd.DataFrame], metas: dict[str, dict], figs_dir: Path, seed: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))
    method_styles = [
        ("ts", "Temperature Scaling (TS)", "#D62728", "o"),
        ("tg_sac_v3_s_loco", "TG-SAC v3 (S — Ours)", "#1F77B4", "s"),
        ("isotonic_smooth", "Isotonic (Smoothed, ε=1e-3)", "#FF7F0E", "^"),
        ("isotonic", "Isotonic (Unsmoothed)", "#9467BD", "D"),
    ]

    for ax, (key, label, _, _) in zip(axes, ARCH_SPECS):
        shift = dfs[key][dfs[key]["severity"] > 0]
        raw_shift = shift[shift["method"] == "raw"].set_index(["corruption", "severity"])
        iso_diag = metas[key].get("isotonic_nll_diagnostic", {})
        smooth_worse_ts = iso_diag.get("smoothed_worse_than_ts_nll_ci95", 0)

        ymax = 0.0
        ymin = 0.0
        iso_ci_inv = 0
        for m_key, m_lbl, color, mk in method_styles:
            m_shift = shift[shift["method"] == m_key].set_index(["corruption", "severity"])
            dece = (m_shift["ece"] - raw_shift["ece"]).values
            dnll = (m_shift["nll"] - raw_shift["nll"]).values
            ymax = max(ymax, float(dnll.max()))
            ymin = min(ymin, float(dnll.min()))
            if m_key == "isotonic":
                iso_ci_inv = int(m_shift["inversion_nll_confirmed"].sum())
            ax.scatter(
                dece,
                dnll,
                s=34,
                alpha=0.78,
                color=color,
                marker=mk,
                edgecolor="black",
                linewidth=0.35,
                label=m_lbl,
            )

        y_top = max(ymax * 1.42 + 0.12, ymax + 0.28)
        y_bot = ymin * 1.15 - 0.08
        ax.axhspan(0.0, y_top, color="#FDE2E2", alpha=0.45, zorder=0)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
        ax.axvline(0.0, color="black", linestyle=":", linewidth=1.1)
        ax.set_ylim(y_bot, y_top)
        ax.set_title(
            f"{label}\nIso>Raw (CI95): {iso_ci_inv}/75 | Smooth Iso>TS: {smooth_worse_ts}/75",
            fontweight="bold",
        )
        ax.set_xlabel("ΔECE = ECE(cal) − ECE(raw)  (← Better)")
        ax.set_ylabel("ΔNLL = NLL(cal) − NLL(raw)  (↑ Worse)")
        ax.grid(True, alpha=0.35)
        ax.text(
            0.03,
            0.95,
            "NLL Inversion Zone (ΔNLL > 0)\nWorse than Uncalibrated Raw",
            transform=ax.transAxes,
            fontsize=8.4,
            fontweight="bold",
            color="#9B1C1C",
            va="top",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.88, "edgecolor": "#D62728"},
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03), frameon=True)
    fig.suptitle(
        f"ECE–NLL Divergence & TG-SAC v3 Dominance (Seed {seed}, 225 Shifted Subsets)",
        fontsize=13.2,
        fontweight="bold",
        y=1.10,
    )
    plt.tight_layout()
    fig.savefig(figs_dir / f"cross_arch_seed{seed}_ece_nll_divergence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_shift_predictability(
    dfs: dict[str, pd.DataFrame],
    metas: dict[str, dict],
    figs_dir: Path,
    seed: int,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))
    palette = {"noise": "#D62728", "blur": "#1F77B4", "weather": "#2CA02C", "digital": "#FF7F0E"}

    for ax, (key, label, _, _) in zip(axes, ARCH_SPECS):
        sub = dfs[key][(dfs[key]["method"] == "ts") & (dfs[key]["severity"] > 0)].copy()
        for cat in ["noise", "blur", "weather", "digital"]:
            grp = sub[sub["category"] == cat]
            ax.scatter(
                grp["shift_score_S"],
                grp["delta_ece"],
                s=36 + 18 * grp["severity"],
                alpha=0.85,
                color=palette[cat],
                edgecolor="black",
                linewidth=0.5,
                label=cat.capitalize(),
            )
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
        sp = metas[key]["spearman_correlations_with_ts_delta_ece"]
        s_info = sp["shift_score_S"]
        e_info = sp["fallback_ent_drift"]
        ax.set_title(
            f"{label}\nρ(S)={s_info['spearman_rho']:+.3f} [{s_info['cluster_ci_low']:+.3f}, {s_info['cluster_ci_high']:+.3f}]\n"
            f"ρ(Ent)={e_info['spearman_rho']:+.3f} [{e_info['cluster_ci_low']:+.3f}, {e_info['cluster_ci_high']:+.3f}]",
            fontweight="bold",
            fontsize=10.8,
        )
        ax.set_xlabel("Shift Score S = MMD_norm + λ·D_z")
        ax.set_ylabel("TS ΔECE = ECE(TS) − ECE(Raw)")
        ax.grid(True, alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Corruption Category", loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06), frameon=True)
    fig.suptitle(
        f"Shift-Score Predictability with 15-Corruption Cluster-Bootstrap 95% CIs (Seed {seed})",
        fontsize=13.2,
        fontweight="bold",
        y=1.15,
    )
    plt.tight_layout()
    fig.savefig(figs_dir / f"cross_arch_seed{seed}_shift_predictability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate cross-architecture comparison tables and figures.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config()
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"
    figs_dir = ROOT / cfg["paths"]["results_dir"] / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    dfs, metas = load_runs(tables_dir, args.seed)
    detail_df, overview_df = build_summary_tables(dfs, metas, tables_dir, args.seed)
    plot_robustness_and_calibration(dfs, figs_dir, args.seed)
    plot_ece_nll_divergence(dfs, metas, figs_dir, args.seed)
    plot_shift_predictability(dfs, metas, figs_dir, args.seed)

    print("=== CROSS-ARCHITECTURE OVERVIEW (SEED", args.seed, ") ===")
    print(overview_df.to_string(index=False))
    print(f"\n[DONE] Saved cross-architecture tables ({len(detail_df)} detail rows) and 3 figures.")


if __name__ == "__main__":
    main()
