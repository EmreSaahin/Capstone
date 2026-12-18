from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.repro import load_config


ARCH_META = [
    ("resnet50", "ResNet-50 (CNN)", "23.52M", "32x32", "2048", "tg_sac_v3_s_loco", "S"),
    ("wrn28_10", "WideResNet-28-10 (Wide CNN)", "36.48M", "32x32", "640", "tg_sac_v3_s_loco", "S"),
    ("vit_small", "ViT-Small/16 (Transformer)", "21.67M", "224x224", "384", "tg_sac_v3_ent_loco", "Ent"),
]
SEEDS = [42, 43, 44]


def fmt_ms(mean_v: float, std_v: float, decimals: int = 4) -> str:
    return f"{mean_v:.{decimals}f} ± {std_v:.{decimals}f}"


def fmt_pct_ms(mean_v: float, std_v: float) -> str:
    return f"{mean_v * 100.0:.2f}% ± {std_v * 100.0:.2f}%"


def run_consistency_audit(tables_dir: Path, figs_dir: Path) -> Dict[str, Any]:
    ms = pd.read_csv(tables_dir / "multiseed_9model_summary.csv")
    w3 = pd.read_csv(tables_dir / "week3_baselines_summary.csv")
    w4_n = pd.read_csv(tables_dir / "week4_step1_ncal_summary.csv")
    w4_b = pd.read_csv(tables_dir / "week4_step2_bins_summary.csv")
    w4_s = pd.read_csv(tables_dir / "week4_step3_streaming_summary.csv")
    w4_c = pd.read_csv(tables_dir / "week4_step4_stat_tests_cluster15.csv")
    w5 = pd.read_csv(tables_dir / "week5_step1_stress_summary.csv")

    checks: List[Dict[str, Any]] = []

    missing_runs = []
    for m_key, _, _, _, _, _, _ in ARCH_META:
        for s in SEEDS:
            run_id = f"{m_key}_seed{s}"
            df_m = pd.read_csv(tables_dir / f"{run_id}_metrics.csv")
            if len(df_m) != 836:
                missing_runs.append(f"{run_id}: rows={len(df_m)}")
    checks.append({
        "check": "per_model_9runs_exact_836_rows",
        "passed": len(missing_runs) == 0,
        "detail": "all 9 models x 76 subsets x 11 methods = 836 rows verified" if not missing_runs else "; ".join(missing_runs),
    })

    max_diff_w3 = 0.0
    for m_key, _, _, _, _, _, _ in ARCH_META:
        for method in ["raw", "ts", "ets", "isotonic_smooth", "tg_sac_v3_s_loco", "tg_sac_v3_ent_loco", "oracle_ts"]:
            a = float(ms[(ms["model"] == m_key) & (ms["method"] == method)]["shift_ece_mean"].iloc[0])
            b = float(w3[(w3["model"] == m_key) & (w3["method"] == method)]["shift_ece_mean"].iloc[0])
            max_diff_w3 = max(max_diff_w3, abs(a - b))
    checks.append({
        "check": "multiseed_vs_week3_synthesis_exact_match",
        "passed": max_diff_w3 <= 1e-5,
        "max_abs_diff": round(max_diff_w3, 7),
    })

    max_diff_ncal = 0.0
    for m_key, _, _, _, _, _, _ in ARCH_META:
        for method in ["ts", "ets", "isotonic_smooth", "tg_sac_v3_s_loco", "tg_sac_v3_ent_loco"]:
            a = float(ms[(ms["model"] == m_key) & (ms["method"] == method)]["shift_ece_mean"].iloc[0])
            b = float(w4_n[(w4_n["model"] == m_key) & (w4_n["method"] == method) & (w4_n["n_cal"] == 5000)]["shift_ece_mean"].iloc[0])
            max_diff_ncal = max(max_diff_ncal, abs(a - b))
    checks.append({
        "check": "multiseed_vs_ncal5000_exact_match",
        "passed": max_diff_ncal <= 1e-4,
        "max_abs_diff": round(max_diff_ncal, 7),
    })

    max_diff_bins = 0.0
    for m_key, _, _, _, _, _, _ in ARCH_META:
        for method in ["raw", "ts", "ets", "isotonic_smooth", "tg_sac_v3_s_loco", "tg_sac_v3_ent_loco", "oracle_ts"]:
            a = float(ms[(ms["model"] == m_key) & (ms["method"] == method)]["shift_ece_mean"].iloc[0])
            b = float(w4_b[(w4_b["model"] == m_key) & (w4_b["method"] == method)]["ece_15_mean"].iloc[0])
            max_diff_bins = max(max_diff_bins, abs(a - b))
    checks.append({
        "check": "multiseed_vs_bins_ece15_exact_match",
        "passed": max_diff_bins <= 1e-4,
        "max_abs_diff": round(max_diff_bins, 7),
    })

    max_diff_stream = 0.0
    for m_key, _, _, _, _, _, _ in ARCH_META:
        a = float(ms[(ms["model"] == m_key) & (ms["method"] == "tg_sac_v3_ent_loco")]["shift_ece_mean"].iloc[0])
        b = float(w4_s[(w4_s["model"] == m_key) & (w4_s["signal"] == "ent") & (w4_s["mode"] == "batch")]["shift_ece_mean"].iloc[0])
        max_diff_stream = max(max_diff_stream, abs(a - b))
    checks.append({
        "check": "multiseed_vs_streaming_batch_exact_match",
        "passed": max_diff_stream <= 1e-4,
        "max_abs_diff": round(max_diff_stream, 7),
    })

    w_neg_vals = w5[(w5["regime"] == "logit_contraction_w_neg") & (w5["method"] == "tg_sac_v3_loco")]["learned_w_mean"].to_numpy()
    w_pos_vals = w5[(w5["regime"] == "underconfident_tid_lt_1") & (w5["method"] == "tg_sac_v3_loco")]["learned_w_mean"].to_numpy()
    checks.append({
        "check": "bidirectional_stress_test_both_signs_verified",
        "passed": bool(np.all(w_pos_vals > 0.0) and np.all(w_neg_vals < 0.0)),
        "w_pos_range": [round(float(w_pos_vals.min()), 4), round(float(w_pos_vals.max()), 4)],
        "w_neg_range": [round(float(w_neg_vals.min()), 4), round(float(w_neg_vals.max()), 4)],
    })

    sig_ts = w4_c[(w4_c["method_b"] == "ts") & (w4_c["method_a"].str.startswith("tg_sac_v3")) & (w4_c["metric"] == "ece")]
    checks.append({
        "check": "cluster15_bhfdr_all_3_arch_sig_vs_ts",
        "passed": bool(len(sig_ts) == 3 and sig_ts["sig_bh_wilcoxon_005"].all()),
        "max_q_wilcoxon": round(float(sig_ts["q_bh_wilcoxon"].max()), 6),
    })

    expected_figs = [
        "cross_arch_seed42_robustness_and_calibration.png",
        "cross_arch_seed42_ece_nll_divergence.png",
        "cross_arch_seed42_shift_predictability.png",
        "multiseed_9model_comparison.png",
        "deep_ensemble_vs_tgsac_v3.png",
        "week3_baselines_comparison.png",
        "week3_severity_comparison.png",
        "week4_ablation_ncal_and_bins.png",
        "week4_ablation_streaming_ema.png",
        "week5_bidirectional_stress_test.png",
    ]
    missing_figs = [f for f in expected_figs if not (figs_dir / f).exists() or (figs_dir / f).stat().st_size < 10000]
    checks.append({
        "check": "core_300dpi_figures_present_and_valid",
        "passed": len(missing_figs) == 0,
        "n_figures_verified": len(expected_figs) - len(missing_figs),
        "missing": missing_figs,
    })

    all_passed = all(c["passed"] for c in checks)
    return {"all_passed": all_passed, "n_checks": len(checks), "checks": checks}


def build_master_tables(tables_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    ms = pd.read_csv(tables_dir / "multiseed_9model_summary.csv")
    sp = pd.read_csv(tables_dir / "multiseed_spearman_summary.csv")
    ens = pd.read_csv(tables_dir / "deep_ensemble_summary.csv")
    w3 = pd.read_csv(tables_dir / "week3_baselines_summary.csv")
    w4_n = pd.read_csv(tables_dir / "week4_step1_ncal_summary.csv")
    w4_b = pd.read_csv(tables_dir / "week4_step2_bins_rank_corr.csv")
    w4_s = pd.read_csv(tables_dir / "week4_step3_streaming_summary.csv")
    w4_c = pd.read_csv(tables_dir / "week4_step4_stat_tests_cluster15.csv")
    w5 = pd.read_csv(tables_dir / "week5_step1_stress_summary.csv")

    t1_rows = []
    for m_key, arch_lbl, params, res, fdim, _, _ in ARCH_META:
        raw_r = ms[(ms["model"] == m_key) & (ms["method"] == "raw")].iloc[0]
        t_ids, peak_ts = [], []
        for s in SEEDS:
            with open(tables_dir / f"{m_key}_seed{s}_summary.json", "r", encoding="utf-8") as f:
                sj = json.load(f)
            t_ids.append(float(sj["ts_temperature_5k"]))
            peak_ts.append(float(sj["oracle_max_temperature"]["max_t_oracle"]))
        t1_rows.append({
            "Architecture": arch_lbl,
            "Parameters": params,
            "Input_Res": res,
            "Feature_Dim": fdim,
            "Seeds": "42, 43, 44 (n=3)",
            "Clean_Acc": fmt_pct_ms(float(raw_r["clean_acc_mean"]), float(raw_r["clean_acc_std"])),
            "S5_Acc": fmt_pct_ms(float(raw_r["s5_acc_mean"]), float(raw_r["s5_acc_std"])),
            "Clean_Raw_ECE": fmt_ms(float(raw_r["clean_ece_mean"]), float(raw_r["clean_ece_std"])),
            "T_ID_5k": fmt_ms(float(np.mean(t_ids)), float(np.std(t_ids, ddof=1)), decimals=3),
            "Peak_Oracle_T": fmt_ms(float(np.mean(peak_ts)), float(np.std(peak_ts, ddof=1)), decimals=2),
        })
    pd.DataFrame(t1_rows).to_csv(out_dir / "table1_models_and_splits.csv", index=False)

    t2_rows = []
    for _, r in w3.iterrows():
        is_ens = int(r["n_subsets_denom"]) == 75
        t2_rows.append({
            "Architecture": r["architecture"],
            "Family": r["family"],
            "Method": r["display_name"],
            "Clean_ECE": f"{r['clean_ece_mean']:.4f}" if is_ens else fmt_ms(float(r["clean_ece_mean"]), float(r["clean_ece_std"])),
            "Shift_ECE": f"{r['shift_ece_mean']:.4f}" if is_ens else fmt_ms(float(r["shift_ece_mean"]), float(r["shift_ece_std"])),
            "S5_ECE": f"{r['s5_ece_mean']:.4f}" if is_ens else fmt_ms(float(r["s5_ece_mean"]), float(r["s5_ece_std"])),
            "Max_Shift_ECE": f"{r['max_shift_ece']:.4f}",
            "Shift_Brier": f"{r['shift_brier_mean']:.4f}" if is_ens else fmt_ms(float(r["shift_brier_mean"]), float(r["shift_brier_std"])),
            "Shift_NLL": f"{r['shift_nll_mean']:.4f}" if is_ens else fmt_ms(float(r["shift_nll_mean"]), float(r["shift_nll_std"])),
            "Confirmed_ECE_Inv": f"{int(r['total_ece_inv'])} / {int(r['n_subsets_denom'])}",
        })
    pd.DataFrame(t2_rows).to_csv(out_dir / "table2_main_baselines_9model.csv", index=False)

    t3_rows = []
    for m_key, arch_lbl, _, _, _, best_v3, v3_tag in ARCH_META:
        ms_m = ms[ms["model"] == m_key].set_index("method")
        es_m = ens[ens["model"] == m_key].set_index("method")
        so_m = w3[(w3["model"] == m_key) & (w3["method"] == "split_oracle_ts")].iloc[0]
        ens_v3_key = "ens_v3_s_loco" if v3_tag == "S" else "ens_v3_ent_loco"
        entries = [
            ("Single TS (1x)", "1x", ms_m.loc["ts"], True),
            (f"Single TG-SAC v3-{v3_tag} (1x)", "1x", ms_m.loc[best_v3], True),
            ("Deep Ensemble Raw (3x)", "3x", es_m.loc["ens_raw"], False),
            ("Deep Ensemble + Member TS (3x)", "3x", es_m.loc["ens_member_ts"], False),
            (f"Deep Ensemble + v3-{v3_tag} (3x)", "3x", es_m.loc[ens_v3_key], False),
        ]
        for lbl, comp, row_d, is_single in entries:
            if is_single:
                t3_rows.append({
                    "Architecture": arch_lbl,
                    "Method": lbl,
                    "Compute": comp,
                    "Clean_Acc": fmt_pct_ms(float(row_d["clean_acc_mean"]), float(row_d["clean_acc_std"])),
                    "S5_Acc": fmt_pct_ms(float(row_d["s5_acc_mean"]), float(row_d["s5_acc_std"])),
                    "Shift_ECE": fmt_ms(float(row_d["shift_ece_mean"]), float(row_d["shift_ece_std"])),
                    "Shift_NLL": fmt_ms(float(row_d["shift_nll_mean"]), float(row_d["shift_nll_std"])),
                    "Shift_AUROC": fmt_ms(float(row_d["shift_auroc_mean"]), float(row_d["shift_auroc_std"])),
                    "Confirmed_ECE_Inv": f"{int(row_d['total_ece_inv_225'])} / 225",
                })
            else:
                t3_rows.append({
                    "Architecture": arch_lbl,
                    "Method": lbl,
                    "Compute": comp,
                    "Clean_Acc": f"{float(row_d['clean_acc']) * 100.0:.2f}%",
                    "S5_Acc": f"{float(row_d['s5_acc']) * 100.0:.2f}%",
                    "Shift_ECE": f"{float(row_d['shift_ece']):.4f}",
                    "Shift_NLL": f"{float(row_d['shift_nll']):.4f}",
                    "Shift_AUROC": f"{float(row_d['shift_auroc']):.4f}",
                    "Confirmed_ECE_Inv": f"{int(row_d['confirmed_ece_inv'])} / 75",
                })
        t3_rows.append({
            "Architecture": arch_lbl,
            "Method": "Split Oracle TS (50/50 Leak-Free)",
            "Compute": "1x (Oracle)",
            "Clean_Acc": fmt_pct_ms(float(ms_m.loc["oracle_ts", "clean_acc_mean"]), float(ms_m.loc["oracle_ts", "clean_acc_std"])),
            "S5_Acc": fmt_pct_ms(float(ms_m.loc["oracle_ts", "s5_acc_mean"]), float(ms_m.loc["oracle_ts", "s5_acc_std"])),
            "Shift_ECE": fmt_ms(float(so_m["shift_ece_mean"]), float(so_m["shift_ece_std"])),
            "Shift_NLL": fmt_ms(float(so_m["shift_nll_mean"]), float(so_m["shift_nll_std"])),
            "Shift_AUROC": f"{float(so_m['shift_auroc_mean']):.4f}",
            "Confirmed_ECE_Inv": f"{int(so_m['total_ece_inv'])} / 225",
        })
    pd.DataFrame(t3_rows).to_csv(out_dir / "table3_deep_ensembles_vs_tgsac.csv", index=False)

    t4_rows = []
    for m_key, arch_lbl, _, _, _, _, _ in ARCH_META:
        zero_probs, raw_w_ts, sm_w_ts = [], 0, 0
        for s in SEEDS:
            with open(tables_dir / f"{m_key}_seed{s}_summary.json", "r", encoding="utf-8") as f:
                diag = json.load(f)["isotonic_nll_diagnostic"]
            zero_probs.append(float(diag["mean_true_prob_below_1e_6"]))
            raw_w_ts += int(diag["unsmoothed_worse_than_ts_nll_ci95"])
            sm_w_ts += int(diag["smoothed_worse_than_ts_nll_ci95"])
        sp_s = sp[(sp["model"] == m_key) & (sp["signal"] == "shift_score_S")].iloc[0]
        sp_e = sp[(sp["model"] == m_key) & (sp["signal"] == "fallback_ent_drift")].iloc[0]
        iso_raw_nll = float(ms[(ms["model"] == m_key) & (ms["method"] == "isotonic")]["shift_nll_mean"].iloc[0])
        iso_sm_nll = float(ms[(ms["model"] == m_key) & (ms["method"] == "isotonic_smooth")]["shift_nll_mean"].iloc[0])
        ts_nll = float(ms[(ms["model"] == m_key) & (ms["method"] == "ts")]["shift_nll_mean"].iloc[0])
        t4_rows.append({
            "Architecture": arch_lbl,
            "Iso_ZeroProb_Rate": fmt_pct_ms(float(np.mean(zero_probs)), float(np.std(zero_probs, ddof=1))),
            "Iso_Raw_NLL": f"{iso_raw_nll:.4f}",
            "Iso_Smooth_NLL": f"{iso_sm_nll:.4f}",
            "TS_NLL": f"{ts_nll:.4f}",
            "Iso_Raw_Worse_TS_CI95": f"{raw_w_ts} / 225",
            "Iso_Smooth_Worse_TS_CI95": f"{sm_w_ts} / 225",
            "Spearman_S_ClusterCI": f"{sp_s['rho_mean']:.3f} [{sp_s['min_cluster_ci_low']:.3f}, {sp_s['max_cluster_ci_high']:.3f}]",
            "Spearman_Ent_ClusterCI": f"{sp_e['rho_mean']:.3f} [{sp_e['min_cluster_ci_low']:.3f}, {sp_e['max_cluster_ci_high']:.3f}]",
        })
    pd.DataFrame(t4_rows).to_csv(out_dir / "table4_isotonic_and_spearman_diagnostics.csv", index=False)

    t5_rows = []
    for m_key, arch_lbl, _, _, _, best_v3, v3_tag in ARCH_META:
        b_arch = w4_b[w4_b["model"] == m_key]
        rho_bin_min = float(b_arch["method_level_spearman"].min())
        sub_bin_min = float(b_arch["subset_level_spearman"].min())
        for m_name, disp in [("ts", "TS"), ("isotonic_smooth", "Iso Smooth"), ("spline", "Spline"), (best_v3, f"TG-SAC v3-{v3_tag}")]:
            r1 = w4_n[(w4_n["model"] == m_key) & (w4_n["method"] == m_name) & (w4_n["n_cal"] == 1000)].iloc[0]
            r2 = w4_n[(w4_n["model"] == m_key) & (w4_n["method"] == m_name) & (w4_n["n_cal"] == 2000)].iloc[0]
            r5 = w4_n[(w4_n["model"] == m_key) & (w4_n["method"] == m_name) & (w4_n["n_cal"] == 5000)].iloc[0]
            t5_rows.append({
                "Architecture": arch_lbl,
                "Method": disp,
                "ECE_1k": f"{r1['shift_ece_mean']:.4f}",
                "ECE_2k": f"{r2['shift_ece_mean']:.4f}",
                "ECE_5k": f"{r5['shift_ece_mean']:.4f}",
                "Delta_ECE_1k_vs_5k": f"{r1['delta_shift_ece_vs_5k']:+.4f}",
                "NLL_1k": f"{r1['shift_nll_mean']:.4f}",
                "NLL_5k": f"{r5['shift_nll_mean']:.4f}",
                "Delta_NLL_1k_vs_5k": f"{r1['delta_shift_nll_vs_5k']:+.4f}",
                "Min_Bin_Method_Rho": f"{rho_bin_min:.4f}",
                "Min_Bin_Subset_Rho": f"{sub_bin_min:.4f}",
            })
    pd.DataFrame(t5_rows).to_csv(out_dir / "table5_ablation_ncal_and_bins.csv", index=False)

    t6_rows = []
    for m_key, arch_lbl, _, _, _, _, _ in ARCH_META:
        sub = w4_s[(w4_s["model"] == m_key) & (w4_s["signal"] == "ent")]
        for mode, w_val, mode_lbl in [
            ("window", 32, "Stateless Mini-Batch (W=32)"),
            ("ema", 32, "Online EMA γ=0.2 (W=32)"),
            ("window", 64, "Stateless Mini-Batch (W=64)"),
            ("ema", 64, "Online EMA γ=0.2 (W=64)"),
            ("window", 256, "Stateless Mini-Batch (W=256)"),
            ("batch", 10000, "Offline Full Batch (N=10,000)"),
        ]:
            r = sub[(sub["mode"] == mode) & (sub["window"] == w_val)].iloc[0]
            t6_rows.append({
                "Architecture": arch_lbl,
                "Streaming_Mode": mode_lbl,
                "Shift_ECE": fmt_ms(float(r["shift_ece_mean"]), float(r["shift_ece_std"])),
                "Shift_NLL": fmt_ms(float(r["shift_nll_mean"]), float(r["shift_nll_std"])),
                "Delta_NLL_vs_Batch": f"{float(r['delta_nll_vs_batch']):+.5f}",
                "Temp_Jitter_Std": f"{float(r['temp_jitter_std_mean']):.4f}",
                "Worse_Than_Raw": f"{int(r['total_worse_raw_225'])} / 225",
            })
    pd.DataFrame(t6_rows).to_csv(out_dir / "table6_ablation_streaming_ema.csv", index=False)

    t7_rows = []
    for _, r in w4_c[w4_c["metric"].isin(["ece", "nll"])].iterrows():
        t7_rows.append({
            "Architecture": r["architecture"],
            "Comparison": r["comparison"],
            "Metric": r["metric"].upper(),
            "Cluster_Wins": f"{int(r['wins_a'])} / {int(r['n_pairs'])}",
            "Mean_Diff": f"{float(r['mean_diff_a_minus_b']):+.5f}",
            "q_BH_Sign": f"{float(r['q_bh_sign']):.5f}",
            "q_BH_Wilcoxon": f"{float(r['q_bh_wilcoxon']):.5f}",
            "Significant_q005": "Yes" if bool(r["sig_bh_wilcoxon_005"]) else "No",
        })
    pd.DataFrame(t7_rows).to_csv(out_dir / "table7_stat_tests_cluster15_bhfdr.csv", index=False)

    t8_rows = []
    for _, r in w5.iterrows():
        reg_lbl = "Regime A: Underconfident (T_ID < 1)" if r["regime"] == "underconfident_tid_lt_1" else "Regime B: Logit Contraction (w < 0)"
        w_str = "—" if pd.isna(r["learned_w_mean"]) else f"{float(r['learned_w_mean']):+.2f} ± {float(r['learned_w_std']):.2f}"
        t8_rows.append({
            "Regime": reg_lbl,
            "Architecture": r["architecture"],
            "Method": r["method"],
            "T_ID": f"{float(r['t_id_mean']):.3f}",
            "T_Shift_Mean": f"{float(r['t_shift_mean_mean']):.3f}",
            "Learned_w": w_str,
            "Clean_ECE": f"{float(r['clean_ece_mean']):.4f}",
            "Shift_ECE": fmt_ms(float(r["shift_ece_mean"]), float(r["shift_ece_std"])),
            "Shift_NLL": fmt_ms(float(r["shift_nll_mean"]), float(r["shift_nll_std"])),
            "Confirmed_ECE_Inv": f"{int(r['total_ece_inv_225'])} / 225",
            "Confirmed_NLL_Inv": f"{int(r['total_nll_inv_225'])} / 225",
        })
    pd.DataFrame(t8_rows).to_csv(out_dir / "table8_bidirectional_stress_test.csv", index=False)


def main() -> None:
    cfg = load_config()
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"
    figs_dir = ROOT / cfg["paths"]["results_dir"] / "figures"
    out_dir = tables_dir / "thesis_master"

    audit = run_consistency_audit(tables_dir, figs_dir)
    build_master_tables(tables_dir, out_dir)
    with open(out_dir / "audit_report.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("=== WEEK 5 STEP 2: CROSS-FILE CONSISTENCY AUDIT ===")
    for chk in audit["checks"]:
        status = "PASS" if chk["passed"] else "FAIL"
        print(f"  [{status}] {chk['check']} -> {chk}")
    assert audit["all_passed"], "Consistency audit failed!"
    print(f"\n[DONE] All {audit['n_checks']} audit checks PASSED. Exported Tables 1–8 to {out_dir}")


if __name__ == "__main__":
    main()
