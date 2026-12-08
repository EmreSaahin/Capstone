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


sns.set_theme(style="whitegrid", context="paper", font_scale=1.25)
plt.rcParams.update({
    "axes.titlesize": 12.5,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.8,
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
    method_order = ["raw", "ts", "ets", "isotonic", "tg_sac_loco", "tg_sac_dual_loco", "oracle_ts"]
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
            c_row = clean[clean["method"] == m].iloc[0]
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
                "confirmed_ece_inv": int(m_shift["inversion_ece_confirmed"].sum()),
                "confirmed_brier_inv": int(m_shift["inversion_brier_confirmed"].sum()),
                "nll_inv_count": int((dnll > 0).sum()),
                "max_delta_nll": round(float(dnll.max()), 5),
            })

        iso_dnll = shift[shift["method"] == "isotonic"].set_index(["corruption", "severity"])["nll"] - raw_shift["nll"]
        sp = meta["spearman_correlations_with_ts_delta_ece"]
        overview_rows.append({
            "model": key,
            "architecture": label,
            "clean_acc_pct": round(float(raw_clean["accuracy"]) * 100.0, 2),
            "s5_acc_pct": round(float(raw_s5["accuracy"].mean()) * 100.0, 2),
            "t_id": round(float(meta["ts_temperature_5k"]), 4),
            "t_dual": round(float(meta["dual_reg_ablation"]["best"]["temperature"]), 4),
            "best_beta": float(meta["dual_reg_ablation"]["best"]["beta"]),
            "raw_shift_ece": round(float(shift[shift["method"] == "raw"]["ece"].mean()), 4),
            "ts_shift_ece": round(float(shift[shift["method"] == "ts"]["ece"].mean()), 4),
            "ets_shift_ece": round(float(shift[shift["method"] == "ets"]["ece"].mean()), 4),
            "tg_sac_dual_shift_ece": round(float(shift[shift["method"] == "tg_sac_dual_loco"]["ece"].mean()), 4),
            "iso_shift_ece": round(float(shift[shift["method"] == "isotonic"]["ece"].mean()), 4),
            "oracle_shift_ece": round(float(shift[shift["method"] == "oracle_ts"]["ece"].mean()), 4),
            "ts_ece_inv_75": int(shift[shift["method"] == "ts"]["inversion_ece_confirmed"].sum()),
            "iso_nll_inv_75": int((iso_dnll > 0).sum()),
            "iso_max_delta_nll": round(float(iso_dnll.max()), 4),
            "spearman_S": round(float(sp["shift_score_S"]["spearman_rho"]), 4),
            "spearman_dz": round(float(sp["d_z"]["spearman_rho"]), 4),
            "spearman_ent": round(float(sp["fallback_ent_drift"]["spearman_rho"]), 4),
        })

    detail_df = pd.DataFrame(detail_rows)
    overview_df = pd.DataFrame(overview_rows)
    detail_df.to_csv(tables_dir / f"cross_arch_seed{seed}_summary.csv", index=False)
    overview_df.to_csv(tables_dir / f"cross_arch_seed{seed}_overview.csv", index=False)
    return detail_df, overview_df


def plot_robustness_and_calibration(dfs: dict[str, pd.DataFrame], figs_dir: Path, seed: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))
    sev_ticks = [0, 1, 2, 3, 4, 5]
    sev_labels = ["Clean", "S1", "S2", "S3", "S4", "S5"]

    for key, label, color, mk in ARCH_SPECS:
        df = dfs[key]
        raw_agg = df[df["method"] == "raw"].groupby("severity")[["accuracy", "ece"]].mean().reset_index()
        tgd_agg = df[df["method"] == "tg_sac_dual_loco"].groupby("severity")[["ece"]].mean().reset_index()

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
            markersize=5.5,
            alpha=0.65,
        )
        axes[1].plot(
            tgd_agg["severity"],
            tgd_agg["ece"],
            label=f"{label.split(' ')[0]} — TG-SAC-Dual",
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

    axes[1].set_title("B. Raw vs. TG-SAC-Dual ECE", fontweight="bold")
    axes[1].set_xticks(sev_ticks)
    axes[1].set_xticklabels(sev_labels)
    axes[1].set_xlabel("Distribution Shift Severity")
    axes[1].set_ylabel("Expected Calibration Error (ECE ↓)")
    axes[1].legend(loc="upper left", frameon=True, fontsize=8.8)
    axes[1].grid(True, alpha=0.35)

    bar_methods = [
        ("raw", "Raw"),
        ("ts", "TS"),
        ("ets", "ETS"),
        ("tg_sac_dual_loco", "TG-SAC\nDual"),
        ("isotonic", "Isotonic*"),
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
                fontsize=7.3,
                rotation=90,
            )

    axes[2].set_title("C. Mean Shifted ECE (75 Subsets)", fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([lbl for _, lbl in bar_methods], fontsize=9.5)
    axes[2].set_ylabel("Mean ECE across 75 Subsets (↓)")
    axes[2].set_ylim(0, 0.215)
    axes[2].legend(loc="upper right", frameon=True)
    axes[2].grid(True, axis="y", alpha=0.35)

    fig.suptitle(
        f"Cross-Architecture Comparison (Seed {seed}): OOD Robustness & Calibration Performance\n"
        "*Isotonic achieves lowest binned ECE but suffers severe NLL inversion in 213 / 225 shifted subsets",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(figs_dir / f"cross_arch_seed{seed}_robustness_and_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ece_nll_divergence(dfs: dict[str, pd.DataFrame], figs_dir: Path, seed: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    method_styles = [
        ("ts", "Temperature Scaling (TS)", "#D62728", "o"),
        ("tg_sac_dual_loco", "TG-SAC-Dual (Ours)", "#1F77B4", "s"),
        ("isotonic", "Isotonic Regression", "#9467BD", "D"),
    ]

    for ax, (key, label, _, _) in zip(axes, ARCH_SPECS):
        shift = dfs[key][dfs[key]["severity"] > 0]
        raw_shift = shift[shift["method"] == "raw"].set_index(["corruption", "severity"])

        ymax = 0.0
        ymin = 0.0
        iso_inv = 0
        ts_inv = 0
        for m_key, m_lbl, color, mk in method_styles:
            m_shift = shift[shift["method"] == m_key].set_index(["corruption", "severity"])
            dece = (m_shift["ece"] - raw_shift["ece"]).values
            dnll = (m_shift["nll"] - raw_shift["nll"]).values
            ymax = max(ymax, float(dnll.max()))
            ymin = min(ymin, float(dnll.min()))
            if m_key == "isotonic":
                iso_inv = int((dnll > 0).sum())
            if m_key == "ts":
                ts_inv = int((dnll > 0).sum())
            ax.scatter(
                dece,
                dnll,
                s=36,
                alpha=0.8,
                color=color,
                marker=mk,
                edgecolor="black",
                linewidth=0.4,
                label=m_lbl,
            )

        y_top = ymax * 1.38 + 0.12
        y_bot = ymin * 1.15 - 0.08
        ax.axhspan(0.0, y_top, color="#FDE2E2", alpha=0.45, zorder=0)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
        ax.axvline(0.0, color="black", linestyle=":", linewidth=1.1)
        ax.set_ylim(y_bot, y_top)
        ax.set_title(
            f"{label}\nIsotonic NLL Inv: {iso_inv}/75 | TS/TG-SAC: {ts_inv}/75",
            fontweight="bold",
        )
        ax.set_xlabel("ΔECE = ECE(cal) − ECE(raw)  (← Better)")
        ax.set_ylabel("ΔNLL = NLL(cal) − NLL(raw)  (↑ Worse)")
        ax.grid(True, alpha=0.35)
        ax.text(
            0.03,
            0.94,
            "NLL Inversion Zone\n(ΔNLL > 0: Worse than Raw)",
            transform=ax.transAxes,
            fontsize=8.8,
            fontweight="bold",
            color="#9B1C1C",
            va="top",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#D62728"},
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), frameon=True)
    fig.suptitle(
        f"Universal Cross-Architecture ECE–NLL Divergence (Seed {seed}, 225 Shifted Subsets)",
        fontsize=13.5,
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
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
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
        rho_s = sp["shift_score_S"]["spearman_rho"]
        rho_dz = sp["d_z"]["spearman_rho"]
        ax.set_title(
            f"{label}\nSpearman ρ(S) = {rho_s:+.4f} | ρ(D_z) = {rho_dz:+.4f}",
            fontweight="bold",
        )
        ax.set_xlabel("Shift Score S = MMD_norm + λ·D_z")
        ax.set_ylabel("TS ΔECE = ECE(TS) − ECE(Raw)")
        ax.grid(True, alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Corruption Category", loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06), frameon=True)
    fig.suptitle(
        f"Universal Shift-Score Predictability Across CNN, Wide CNN, and ViT (Seed {seed})",
        fontsize=13.5,
        fontweight="bold",
        y=1.14,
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
    plot_ece_nll_divergence(dfs, figs_dir, args.seed)
    plot_shift_predictability(dfs, metas, figs_dir, args.seed)

    print("=== CROSS-ARCHITECTURE OVERVIEW (SEED", args.seed, ") ===")
    print(overview_df.to_string(index=False))
    print(f"\n[DONE] Saved cross-architecture tables ({len(detail_df)} detail rows) and 3 figures.")


if __name__ == "__main__":
    main()
