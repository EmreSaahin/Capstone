from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.methods import TemperatureScaler
from src.evaluation.metrics import evaluate_all_metrics, paired_bootstrap_delta, softmax_np
from src.utils.repro import get_all_corruptions, get_corruption_to_category, load_config


sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams.update({
    "axes.titlesize": 12.2,
    "axes.labelsize": 11.2,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.2,
    "legend.fontsize": 9.2,
})

ARCH_SPECS = [
    ("resnet50", "ResNet-50 (CNN)", "#D62728", "o", "tg_sac_v3_s_loco"),
    ("wrn28_10", "WideResNet-28-10 (Wide CNN)", "#1F77B4", "s", "tg_sac_v3_s_loco"),
    ("vit_small", "ViT-Small/16 (Transformer)", "#2CA02C", "^", "tg_sac_v3_ent_loco"),
]
SEEDS = [42, 43, 44]


def aggregate_multiseed(tables_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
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

    summary_rows: List[Dict[str, Any]] = []
    spearman_rows: List[Dict[str, Any]] = []

    for model_key, label, _, _, _ in ARCH_SPECS:
        seed_dfs = []
        seed_metas = []
        for s in SEEDS:
            run_id = f"{model_key}_seed{s}"
            seed_dfs.append(pd.read_csv(tables_dir / f"{run_id}_metrics.csv"))
            with open(tables_dir / f"{run_id}_summary.json", "r", encoding="utf-8") as f:
                seed_metas.append(json.load(f))

        for sig in ["shift_score_S", "mmd_norm", "d_z", "fallback_msp_drift", "fallback_ent_drift"]:
            rhos = np.array([m["spearman_correlations_with_ts_delta_ece"][sig]["spearman_rho"] for m in seed_metas])
            ci_lo = np.array([m["spearman_correlations_with_ts_delta_ece"][sig]["cluster_ci_low"] for m in seed_metas])
            ci_hi = np.array([m["spearman_correlations_with_ts_delta_ece"][sig]["cluster_ci_high"] for m in seed_metas])
            spearman_rows.append({
                "model": model_key,
                "architecture": label,
                "signal": sig,
                "rho_mean": round(float(rhos.mean()), 5),
                "rho_std": round(float(rhos.std(ddof=1)), 5),
                "min_cluster_ci_low": round(float(ci_lo.min()), 5),
                "max_cluster_ci_high": round(float(ci_hi.max()), 5),
            })

        for m in method_order:
            per_seed = []
            for df in seed_dfs:
                clean = df[(df["severity"] == 0) & (df["method"] == m)].iloc[0]
                shift = df[(df["severity"] > 0) & (df["method"] == m)]
                s5 = df[(df["severity"] == 5) & (df["method"] == m)]
                per_seed.append({
                    "clean_acc": float(clean["accuracy"]),
                    "s5_acc": float(s5["accuracy"].mean()),
                    "clean_ece": float(clean["ece"]),
                    "shift_ece": float(shift["ece"].mean()),
                    "s5_ece": float(s5["ece"].mean()),
                    "shift_brier": float(shift["brier"].mean()),
                    "shift_nll": float(shift["nll"].mean()),
                    "s5_nll": float(s5["nll"].mean()),
                    "shift_auroc": float(shift["miscls_auroc"].mean()),
                    "ece_inv": int(shift["inversion_ece_confirmed"].sum()),
                    "brier_inv": int(shift["inversion_brier_confirmed"].sum()),
                    "nll_inv": int(shift["inversion_nll_confirmed"].sum()),
                })
            ps_df = pd.DataFrame(per_seed)
            rec: Dict[str, Any] = {
                "model": model_key,
                "architecture": label,
                "method": m,
                "n_seeds": len(SEEDS),
            }
            for col in ["clean_acc", "s5_acc", "clean_ece", "shift_ece", "s5_ece", "shift_brier", "shift_nll", "s5_nll", "shift_auroc"]:
                rec[f"{col}_mean"] = round(float(ps_df[col].mean()), 5)
                rec[f"{col}_std"] = round(float(ps_df[col].std(ddof=1)), 5)
            rec["total_ece_inv_225"] = int(ps_df["ece_inv"].sum())
            rec["total_brier_inv_225"] = int(ps_df["brier_inv"].sum())
            rec["total_nll_inv_225"] = int(ps_df["nll_inv"].sum())
            summary_rows.append(rec)

    ms_df = pd.DataFrame(summary_rows)
    sp_df = pd.DataFrame(spearman_rows)
    ms_df.to_csv(tables_dir / "multiseed_9model_summary.csv", index=False)
    sp_df.to_csv(tables_dir / "multiseed_spearman_summary.csv", index=False)
    return ms_df, sp_df


def evaluate_deep_ensembles(cfg: dict, cache_root: Path, tables_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_bins = int(cfg["evaluation"]["ece_bins"])
    n_boot = int(cfg["evaluation"]["bootstrap_samples"])
    boot_seed = int(cfg["evaluation"]["bootstrap_seed"])
    ci_level = float(cfg["evaluation"]["ci_level"])
    all_corrs = get_all_corruptions(cfg)
    corr_to_cat = get_corruption_to_category(cfg)
    severities = cfg["corruptions"]["severities"]

    rows: List[Dict[str, Any]] = []

    for model_key, label, _, _, best_v3_method in ARCH_SPECS:
        print(f"=== Evaluating 3-Seed Deep Ensemble (M=3) for {label} ===")
        seed_tables = {s: pd.read_csv(tables_dir / f"{model_key}_seed{s}_metrics.csv") for s in SEEDS}
        seed_t_id = {}
        seed_t_v3s = {}
        seed_t_v3e = {}
        for s in SEEDS:
            df_s = seed_tables[s]
            seed_t_id[s] = float(df_s[(df_s["method"] == "ts") & (df_s["severity"] == 0)]["t_applied"].iloc[0])
            sub_s = df_s[df_s["method"] == "tg_sac_v3_s_loco"]
            seed_t_v3s[s] = {(r["corruption"], int(r["severity"])): float(r["t_applied"]) for _, r in sub_s.iterrows()}
            sub_e = df_s[df_s["method"] == "tg_sac_v3_ent_loco"]
            seed_t_v3e[s] = {(r["corruption"], int(r["severity"])): float(r["t_applied"]) for _, r in sub_e.iterrows()}

        cal_logits_list = [np.load(cache_root / f"{model_key}_seed{s}" / "cal_5k.npz")["logits"].astype(np.float64) for s in SEEDS]
        cal_labels = np.load(cache_root / f"{model_key}_seed{SEEDS[0]}" / "cal_5k.npz")["labels"].astype(np.int64)
        cal_ens_probs = np.mean([softmax_np(l, 1.0) for l in cal_logits_list], axis=0)
        cal_ens_logp = np.log(np.clip(cal_ens_probs, 1e-12, 1.0))
        ens_post_ts = TemperatureScaler(beta=0.0).fit(cal_ens_logp, cal_labels)
        print(f"    Post-hoc Ensemble TS temperature (on log p_ens): T = {ens_post_ts.temperature:.4f}")

        subsets = [("clean", "clean", 0)]
        for c in all_corrs:
            for sev in severities:
                subsets.append((c, corr_to_cat[c], sev))

        for c, cat, sev in subsets:
            logits_list = []
            labels = None
            for s in SEEDS:
                fp = (
                    cache_root / f"{model_key}_seed{s}" / "clean_test.npz"
                    if sev == 0
                    else cache_root / f"{model_key}_seed{s}" / "cifar10c" / f"{c}_s{sev}.npz"
                )
                d = np.load(fp)
                logits_list.append(d["logits"].astype(np.float64))
                if labels is None:
                    labels = d["labels"].astype(np.int64)

            p_ens_raw = np.mean([softmax_np(l, 1.0) for l in logits_list], axis=0)
            p_ens_ts = np.mean([softmax_np(l, seed_t_id[s]) for l, s in zip(logits_list, SEEDS)], axis=0)
            p_ens_post_ts = ens_post_ts.predict_proba(np.log(np.clip(p_ens_raw, 1e-12, 1.0)))
            p_ens_v3_s = np.mean([softmax_np(l, seed_t_v3s[s][(c, sev)]) for l, s in zip(logits_list, SEEDS)], axis=0)
            p_ens_v3_e = np.mean([softmax_np(l, seed_t_v3e[s][(c, sev)]) for l, s in zip(logits_list, SEEDS)], axis=0)

            ens_methods = {
                "ens_raw": p_ens_raw,
                "ens_member_ts": p_ens_ts,
                "ens_post_ts": p_ens_post_ts,
                "ens_v3_s_loco": p_ens_v3_s,
                "ens_v3_ent_loco": p_ens_v3_e,
            }

            for em_name, probs in ens_methods.items():
                met = evaluate_all_metrics(probs, labels, n_bins=n_bins)
                rec: Dict[str, Any] = {
                    "model": model_key,
                    "architecture": label,
                    "category": cat,
                    "corruption": c,
                    "severity": sev,
                    "method": em_name,
                    **met,
                }
                if em_name != "ens_raw":
                    boot = paired_bootstrap_delta(
                        probs, p_ens_raw, labels, n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
                    )
                    rec.update(boot)
                else:
                    rec.update({
                        "delta_ece": 0.0,
                        "delta_ece_ci_low": 0.0,
                        "delta_ece_ci_high": 0.0,
                        "inversion_ece_confirmed": False,
                        "delta_brier": 0.0,
                        "delta_brier_ci_low": 0.0,
                        "delta_brier_ci_high": 0.0,
                        "inversion_brier_confirmed": False,
                        "delta_nll": 0.0,
                        "delta_nll_ci_low": 0.0,
                        "delta_nll_ci_high": 0.0,
                        "inversion_nll_confirmed": False,
                    })
                rows.append(rec)

    ens_df = pd.DataFrame(rows)
    ens_df.to_csv(tables_dir / "deep_ensemble_metrics.csv", index=False)

    ens_summary_rows = []
    for model_key, label, _, _, _ in ARCH_SPECS:
        sub_m = ens_df[ens_df["model"] == model_key]
        for em in ["ens_raw", "ens_member_ts", "ens_post_ts", "ens_v3_s_loco", "ens_v3_ent_loco"]:
            clean = sub_m[(sub_m["severity"] == 0) & (sub_m["method"] == em)].iloc[0]
            shift = sub_m[(sub_m["severity"] > 0) & (sub_m["method"] == em)]
            s5 = sub_m[(sub_m["severity"] == 5) & (sub_m["method"] == em)]
            ens_summary_rows.append({
                "model": model_key,
                "architecture": label,
                "method": em,
                "clean_acc": round(float(clean["accuracy"]), 5),
                "s5_acc": round(float(s5["accuracy"].mean()), 5),
                "clean_ece": round(float(clean["ece"]), 5),
                "shift_ece": round(float(shift["ece"].mean()), 5),
                "s5_ece": round(float(s5["ece"].mean()), 5),
                "shift_brier": round(float(shift["brier"].mean()), 5),
                "shift_nll": round(float(shift["nll"].mean()), 5),
                "s5_nll": round(float(s5["nll"].mean()), 5),
                "shift_auroc": round(float(shift["miscls_auroc"].mean()), 5),
                "confirmed_ece_inv": int(shift["inversion_ece_confirmed"].sum()),
                "confirmed_brier_inv": int(shift["inversion_brier_confirmed"].sum()),
                "confirmed_nll_inv": int(shift["inversion_nll_confirmed"].sum()),
            })
    ens_summ = pd.DataFrame(ens_summary_rows)
    ens_summ.to_csv(tables_dir / "deep_ensemble_summary.csv", index=False)
    return ens_df, ens_summ


def plot_multiseed_and_ensemble_figures(
    ms_df: pd.DataFrame,
    ens_df: pd.DataFrame,
    ens_summ: pd.DataFrame,
    tables_dir: Path,
    figs_dir: Path,
) -> None:
    bar_entries = [
        ("raw", "Raw\n(1×)", "single"),
        ("ts", "TS\n(1×)", "single"),
        ("ets", "ETS\n(1×)", "single"),
        ("isotonic_smooth", "Iso Sm.\n(1×)", "single"),
        ("ens_raw", "Ensemble\nRaw (3×)", "ens"),
        ("tg_sac_v3_s_loco", "TG-SAC\nv3 S (1×)", "single"),
        ("tg_sac_v3_ent_loco", "TG-SAC\nv3 Ent (1×)", "single"),
        ("ens_v3_s_loco", "Ens +\nv3 S (3×)", "ens"),
        ("oracle_ts", "Oracle\nTS (1×)", "single"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17.2, 8.6))
    x = np.arange(len(bar_entries))
    bar_colors = ["#555555", "#D62728", "#FF7F0E", "#8C564B", "#7F7F7F", "#1F77B4", "#17BECF", "#0B3C5D", "#2CA02C"]

    for col_idx, (model_key, label, _, _, _) in enumerate(ARCH_SPECS):
        ms_m = ms_df[ms_df["model"] == model_key].set_index("method")
        es_m = ens_summ[ens_summ["model"] == model_key].set_index("method")

        for row_idx, (metric_key, ylabel) in enumerate([("shift_ece", "Mean Shifted ECE (↓)"), ("shift_nll", "Mean Shifted NLL (↓)")]):
            ax = axes[row_idx, col_idx]
            means, stds = [], []
            for m_key, _, src in bar_entries:
                if src == "single":
                    means.append(float(ms_m.loc[m_key, f"{metric_key}_mean"]))
                    stds.append(float(ms_m.loc[m_key, f"{metric_key}_std"]))
                else:
                    means.append(float(es_m.loc[m_key, metric_key]))
                    stds.append(0.0)

            bars = ax.bar(x, means, yerr=stds, capsize=3.5, color=bar_colors, alpha=0.9, edgecolor="black", linewidth=0.55)
            ymax = max(m + s for m, s in zip(means, stds))
            ax.set_ylim(0, ymax * 1.24)
            for bar, mean_v, std_v in zip(bars, means, stds):
                txt = f"{mean_v:.3f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    mean_v + std_v + ymax * 0.025,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="semibold",
                    rotation=90,
                )
            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl, _ in bar_entries], fontsize=8.0)
            if col_idx == 0:
                ax.set_ylabel(ylabel, fontweight="bold")
            if row_idx == 0:
                ax.set_title(label, fontweight="bold", fontsize=12.5)
            ax.grid(True, axis="y", alpha=0.35)

    fig.suptitle(
        "9-Model Multi-Seed (Mean ± Std across Seeds 42–44) vs. 3-Seed Deep Ensembles (M=3) across 75 CIFAR-10-C Subsets",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(figs_dir / "multiseed_9model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(16.2, 11.2))
    sev_ticks = [0, 1, 2, 3, 4, 5]
    sev_labels = ["Clean", "S1", "S2", "S3", "S4", "S5"]

    for col_idx, (model_key, label, _, _, best_v3) in enumerate(ARCH_SPECS):
        seed_dfs = [pd.read_csv(tables_dir / f"{model_key}_seed{s}_metrics.csv") for s in SEEDS]
        all_single = pd.concat(seed_dfs, ignore_index=True)
        ens_m = ens_df[ens_df["model"] == model_key]
        best_ens_v3 = "ens_v3_s_loco" if best_v3 == "tg_sac_v3_s_loco" else "ens_v3_ent_loco"
        v3_tag = "S" if best_v3 == "tg_sac_v3_s_loco" else "Ent"

        curves = [
            ("Single TS (1×)", all_single[all_single["method"] == "ts"], "#D62728", "--", "s", True),
            (f"Single TG-SAC v3-{v3_tag} (1×)", all_single[all_single["method"] == best_v3], "#1F77B4", "-", "P", True),
            ("Deep Ensemble Raw (3×)", ens_m[ens_m["method"] == "ens_raw"], "#555555", "-.", "o", False),
            (f"Deep Ensemble + v3-{v3_tag} (3×)", ens_m[ens_m["method"] == best_ens_v3], "#2CA02C", "-", "^", False),
        ]

        for row_idx, (metric, ylabel, scale) in enumerate([
            ("accuracy", "Top-1 Accuracy (%) ↑", 100.0),
            ("ece", "Expected Calibration Error (↓)", 1.0),
            ("nll", "Negative Log-Likelihood (↓)", 1.0),
        ]):
            ax = axes[row_idx, col_idx]
            for c_lbl, sub_df, color, ls, mk, is_multi in curves:
                if is_multi:
                    per_seed_sev = sub_df.groupby(["seed", "severity"])[metric].mean().reset_index()
                    agg = per_seed_sev.groupby("severity")[metric].agg(["mean", "std"]).reset_index()
                    y_m = agg["mean"].values * scale
                    y_s = agg["std"].values * scale
                    ax.plot(agg["severity"], y_m, label=c_lbl, color=color, linestyle=ls, marker=mk, lw=2.1, ms=5.8)
                    ax.fill_between(agg["severity"], y_m - y_s, y_m + y_s, color=color, alpha=0.14)
                else:
                    agg = sub_df.groupby("severity")[metric].mean().reset_index()
                    ax.plot(agg["severity"], agg[metric].values * scale, label=c_lbl, color=color, linestyle=ls, marker=mk, lw=2.2, ms=5.8)

            ax.set_xticks(sev_ticks)
            ax.set_xticklabels(sev_labels)
            if row_idx == 2:
                ax.set_xlabel("Distribution Shift Severity")
            if col_idx == 0:
                ax.set_ylabel(ylabel, fontweight="bold")
            if row_idx == 0:
                ax.set_title(label, fontweight="bold", fontsize=12.5)
            ax.grid(True, alpha=0.35)
            if row_idx == 0:
                ax.legend(loc="lower left", fontsize=8.3, frameon=True)

    fig.suptitle(
        "Compute-Efficiency & Calibration Frontier: 1× Single-Model TG-SAC v3 vs. 3× Deep Ensembles (M=3)",
        fontsize=13.8,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(figs_dir / "deep_ensemble_vs_tgsac_v3.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"
    figs_dir = ROOT / cfg["paths"]["results_dir"] / "figures"
    cache_root = ROOT / cfg["paths"]["cache_dir"]

    ms_df, sp_df = aggregate_multiseed(tables_dir)
    ens_df, ens_summ = evaluate_deep_ensembles(cfg, cache_root, tables_dir)
    plot_multiseed_and_ensemble_figures(ms_df, ens_df, ens_summ, tables_dir, figs_dir)

    print("\n=== 9-MODEL MULTI-SEED SUMMARY (MEAN ± STD) ===")
    key_m = ["raw", "ts", "ets", "isotonic_smooth", "tg_sac_v3_s_loco", "tg_sac_v3_ent_loco", "oracle_ts"]
    print(
        ms_df[ms_df["method"].isin(key_m)][
            ["model", "method", "clean_acc_mean", "s5_acc_mean", "shift_ece_mean", "shift_ece_std", "shift_nll_mean", "total_ece_inv_225"]
        ].to_string(index=False)
    )

    print("\n=== 3-SEED DEEP ENSEMBLE (M=3) SUMMARY ===")
    print(
        ens_summ[
            ["model", "method", "clean_acc", "s5_acc", "shift_ece", "shift_brier", "shift_nll", "confirmed_ece_inv", "confirmed_nll_inv"]
        ].to_string(index=False)
    )
    print("\n[DONE] Saved multiseed_9model_summary.csv, multiseed_spearman_summary.csv, deep_ensemble_metrics.csv, deep_ensemble_summary.csv, and 2 synthesis figures.")


if __name__ == "__main__":
    main()
