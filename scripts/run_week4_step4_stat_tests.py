from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.repro import load_config


ARCH_SPECS = [
    ("resnet50", "ResNet-50 (CNN)", "tg_sac_v3_s_loco"),
    ("wrn28_10", "WideResNet-28-10 (Wide CNN)", "tg_sac_v3_s_loco"),
    ("vit_small", "ViT-Small/16 (Transformer)", "tg_sac_v3_ent_loco"),
]
SEEDS = [42, 43, 44]
METRICS = ["ece", "brier", "nll"]


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    ranked_p = p[order]
    q_sorted = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = ranked_p[i] * m / rank
        running_min = min(running_min, val)
        q_sorted[i] = min(running_min, 1.0)
    q = np.empty(m, dtype=np.float64)
    q[order] = q_sorted
    return q


def run_paired_stats(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n_total = len(diff)
    wins_a = int(np.sum(diff < 0.0))
    wins_b = int(np.sum(diff > 0.0))
    ties = int(np.sum(diff == 0.0))
    n_non_tie = wins_a + wins_b

    if n_non_tie == 0:
        p_sign = 1.0
        p_wilc = 1.0
    else:
        p_sign = float(binomtest(wins_a, n=n_non_tie, p=0.5, alternative="two-sided").pvalue)
        nz = diff[diff != 0.0]
        if np.all(np.abs(nz) < 1e-15):
            p_wilc = 1.0
        else:
            p_wilc = float(wilcoxon(nz, alternative="two-sided").pvalue)

    return {
        "n_pairs": n_total,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "win_rate_a": round(wins_a / max(n_total, 1), 4),
        "mean_diff_a_minus_b": round(float(np.mean(diff)), 6),
        "median_diff_a_minus_b": round(float(np.median(diff)), 6),
        "p_sign": p_sign,
        "p_wilcoxon": p_wilc,
    }


def load_unified_shifted(tables_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    core_frames = []
    for model_key, _, _ in ARCH_SPECS:
        for seed in SEEDS:
            core_frames.append(pd.read_csv(tables_dir / f"{model_key}_seed{seed}_metrics.csv"))
    core_df = pd.concat(core_frames, ignore_index=True)

    keep_cols = ["model", "seed", "corruption", "severity", "method", "ece", "brier", "nll"]
    frames = [core_df[keep_cols]]
    for fn in [
        "week3_step1_spline_metrics.csv",
        "week3_step2_tomani_metrics.csv",
        "week3_step3_yu_metrics.csv",
    ]:
        frames.append(pd.read_csv(tables_dir / fn)[keep_cols])

    single_df = pd.concat(frames, ignore_index=True)
    single_df = single_df[single_df["severity"] > 0].copy()

    ens_df = pd.read_csv(tables_dir / "deep_ensemble_metrics.csv")
    ens_df = ens_df[ens_df["severity"] > 0][["model", "corruption", "severity", "method", "ece", "brier", "nll"]].copy()
    return single_df, ens_df


def main() -> None:
    cfg = load_config()
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"
    single_df, ens_df = load_unified_shifted(tables_dir)

    cluster_rows: List[Dict[str, Any]] = []
    subset_rows: List[Dict[str, Any]] = []

    for model_key, arch_label, best_v3 in ARCH_SPECS:
        s_mod = single_df[single_df["model"] == model_key]
        e_mod = ens_df[ens_df["model"] == model_key]

        pairs: List[Tuple[str, str, str]] = [
            (best_v3, "ts", f"{best_v3} vs ts"),
            (best_v3, "ets", f"{best_v3} vs ets"),
            (best_v3, "isotonic_smooth", f"{best_v3} vs isotonic_smooth"),
            (best_v3, "spline", f"{best_v3} vs spline"),
            (best_v3, "tomani_pert_ts", f"{best_v3} vs tomani_pert_ts"),
            (best_v3, "yu_linear_s_loco", f"{best_v3} vs yu_linear_s_loco"),
            (best_v3, "yu_mdts_multi_loco", f"{best_v3} vs yu_mdts_multi_loco"),
            ("tg_sac_v3_s_loco", "tg_sac_v3_ent_loco", "tg_sac_v3_s_loco vs tg_sac_v3_ent_loco"),
            ("isotonic_smooth", "ts", "isotonic_smooth vs ts"),
        ]

        for m_a, m_b, comp_lbl in pairs:
            df_a = s_mod[s_mod["method"] == m_a].set_index(["seed", "corruption", "severity"]).sort_index()
            df_b = s_mod[s_mod["method"] == m_b].set_index(["seed", "corruption", "severity"]).sort_index()
            common_idx = df_a.index.intersection(df_b.index)
            df_a = df_a.loc[common_idx]
            df_b = df_b.loc[common_idx]

            cl_a = df_a.groupby("corruption")[METRICS].mean().sort_index()
            cl_b = df_b.groupby("corruption")[METRICS].mean().sort_index()

            for metric in METRICS:
                st_sub = run_paired_stats(df_a[metric].to_numpy(), df_b[metric].to_numpy())
                subset_rows.append({
                    "model": model_key,
                    "architecture": arch_label,
                    "comparison": comp_lbl,
                    "method_a": m_a,
                    "method_b": m_b,
                    "metric": metric,
                    **st_sub,
                })
                st_cl = run_paired_stats(cl_a[metric].to_numpy(), cl_b[metric].to_numpy())
                cluster_rows.append({
                    "model": model_key,
                    "architecture": arch_label,
                    "comparison": comp_lbl,
                    "method_a": m_a,
                    "method_b": m_b,
                    "metric": metric,
                    **st_cl,
                })

        df_v3_mean = (
            s_mod[s_mod["method"] == best_v3]
            .groupby(["corruption", "severity"])[METRICS]
            .mean()
            .sort_index()
        )
        df_ens_raw = (
            e_mod[e_mod["method"] == "ens_raw"]
            .set_index(["corruption", "severity"])[METRICS]
            .sort_index()
        )
        cl_v3 = df_v3_mean.groupby("corruption")[METRICS].mean().sort_index()
        cl_ens = df_ens_raw.groupby("corruption")[METRICS].mean().sort_index()

        for metric in METRICS:
            st_sub = run_paired_stats(df_v3_mean[metric].to_numpy(), df_ens_raw[metric].to_numpy())
            subset_rows.append({
                "model": model_key,
                "architecture": arch_label,
                "comparison": f"{best_v3} (1x) vs ens_raw (3x)",
                "method_a": best_v3,
                "method_b": "ens_raw",
                "metric": metric,
                **st_sub,
            })
            st_cl = run_paired_stats(cl_v3[metric].to_numpy(), cl_ens[metric].to_numpy())
            cluster_rows.append({
                "model": model_key,
                "architecture": arch_label,
                "comparison": f"{best_v3} (1x) vs ens_raw (3x)",
                "method_a": best_v3,
                "method_b": "ens_raw",
                "metric": metric,
                **st_cl,
            })

    for out_name, row_list in [
        ("week4_step4_stat_tests_cluster15.csv", cluster_rows),
        ("week4_step4_stat_tests_subset.csv", subset_rows),
    ]:
        out_df = pd.DataFrame(row_list)
        out_df["q_bh_sign"] = benjamini_hochberg(out_df["p_sign"].to_numpy())
        out_df["q_bh_wilcoxon"] = benjamini_hochberg(out_df["p_wilcoxon"].to_numpy())
        out_df["sig_bh_sign_005"] = out_df["q_bh_sign"] < 0.05
        out_df["sig_bh_wilcoxon_005"] = out_df["q_bh_wilcoxon"] < 0.05
        out_df.to_csv(tables_dir / out_name, index=False)

    cl_df = pd.read_csv(tables_dir / "week4_step4_stat_tests_cluster15.csv")
    print("=== WEEK 4 STEP 4: CLUSTER-LEVEL (n=15 CORRUPTION FAMILIES) PAIRED TESTS + BH-FDR (ECE) ===")
    ece_view = cl_df[cl_df["metric"] == "ece"]
    print(
        ece_view[
            ["model", "comparison", "wins_a", "n_pairs", "mean_diff_a_minus_b", "p_sign", "q_bh_sign", "q_bh_wilcoxon", "sig_bh_wilcoxon_005"]
        ].to_string(index=False)
    )
    print("\n=== CLUSTER-LEVEL (n=15) PAIRED TESTS + BH-FDR (NLL) ===")
    nll_view = cl_df[cl_df["metric"] == "nll"]
    print(
        nll_view[
            ["model", "comparison", "wins_a", "n_pairs", "mean_diff_a_minus_b", "p_sign", "q_bh_sign", "q_bh_wilcoxon", "sig_bh_wilcoxon_005"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
