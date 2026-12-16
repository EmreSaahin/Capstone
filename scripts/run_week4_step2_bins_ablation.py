from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.methods import EnsembleTemperatureScaler, MulticlassIsotonicCalibrator
from src.calibration.shift_baselines import SplineCalibrator
from src.evaluation.metrics import compute_adaece, compute_ece, softmax_np
from src.utils.repro import load_config


MODELS = [
    ("resnet50", "ResNet-50 (CNN)"),
    ("wrn28_10", "WideResNet-28-10 (Wide CNN)"),
    ("vit_small", "ViT-Small/16 (Transformer)"),
]
SEEDS = [42, 43, 44]
METHODS = [
    "raw",
    "ts",
    "ets",
    "isotonic_smooth",
    "spline",
    "tomani_pert_ts",
    "yu_linear_s_loco",
    "yu_mdts_multi_loco",
    "tg_sac_v3_s_loco",
    "tg_sac_v3_ent_loco",
    "oracle_ts",
]


def main() -> None:
    cfg = load_config()
    cache_root = ROOT / cfg["paths"]["cache_dir"]
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"

    tomani_df = pd.read_csv(tables_dir / "week3_step2_tomani_metrics.csv")
    yu_df = pd.read_csv(tables_dir / "week3_step3_yu_metrics.csv")

    per_seed_rows: List[Dict[str, Any]] = []
    subset_rows: List[Dict[str, Any]] = []

    for model_key, arch_label in MODELS:
        for seed in SEEDS:
            run_id = f"{model_key}_seed{seed}"
            cdir = cache_root / run_id

            cal = np.load(cdir / "cal_5k.npz")
            cal_lg = cal["logits"].astype(np.float64)
            cal_lb = cal["labels"].astype(np.int64)
            ets_cal = EnsembleTemperatureScaler().fit(cal_lg, cal_lb)
            iso_cal = MulticlassIsotonicCalibrator().fit(cal_lg, cal_lb)
            spl_cal = SplineCalibrator().fit(cal_lg, cal_lb)

            core_df = pd.read_csv(tables_dir / f"{run_id}_metrics.csv")
            tom_sub = tomani_df[(tomani_df["model"] == model_key) & (tomani_df["seed"] == seed)]
            yu_sub = yu_df[(yu_df["model"] == model_key) & (yu_df["seed"] == seed)]

            temp_lookup: Dict[tuple, float] = {}
            for m_tag in ["ts", "tg_sac_v3_s_loco", "tg_sac_v3_ent_loco", "oracle_ts"]:
                sub = core_df[core_df["method"] == m_tag]
                for _, r in sub.iterrows():
                    temp_lookup[(m_tag, str(r["corruption"]), int(r["severity"]))] = float(r["t_applied"])
            for _, r in tom_sub.iterrows():
                temp_lookup[("tomani_pert_ts", str(r["corruption"]), int(r["severity"]))] = float(r["t_applied"])
            for _, r in yu_sub.iterrows():
                temp_lookup[(str(r["method"]), str(r["corruption"]), int(r["severity"]))] = float(r["t_applied"])

            shift_meta = core_df[(core_df["method"] == "raw") & (core_df["severity"] > 0)][["corruption", "severity"]].drop_duplicates()

            accum: Dict[str, List[Dict[str, float]]] = {m: [] for m in METHODS}
            for _, row in shift_meta.iterrows():
                c_name = str(row["corruption"])
                sev = int(row["severity"])
                d = np.load(cdir / "cifar10c" / f"{c_name}_s{sev}.npz")
                lg = d["logits"].astype(np.float64)
                lb = d["labels"].astype(np.int64)

                probs_map = {
                    "raw": softmax_np(lg, 1.0),
                    "ts": softmax_np(lg, temp_lookup[("ts", c_name, sev)]),
                    "ets": ets_cal.predict_proba(lg),
                    "isotonic_smooth": iso_cal.predict_proba(lg, smooth_eps=1e-3),
                    "spline": spl_cal.predict_proba(lg),
                    "tomani_pert_ts": softmax_np(lg, temp_lookup[("tomani_pert_ts", c_name, sev)]),
                    "yu_linear_s_loco": softmax_np(lg, temp_lookup[("yu_linear_s_loco", c_name, sev)]),
                    "yu_mdts_multi_loco": softmax_np(lg, temp_lookup[("yu_mdts_multi_loco", c_name, sev)]),
                    "tg_sac_v3_s_loco": softmax_np(lg, temp_lookup[("tg_sac_v3_s_loco", c_name, sev)]),
                    "tg_sac_v3_ent_loco": softmax_np(lg, temp_lookup[("tg_sac_v3_ent_loco", c_name, sev)]),
                    "oracle_ts": softmax_np(lg, temp_lookup[("oracle_ts", c_name, sev)]),
                }

                for m_name, p in probs_map.items():
                    e10 = compute_ece(p, lb, n_bins=10)
                    e15 = compute_ece(p, lb, n_bins=15)
                    e30 = compute_ece(p, lb, n_bins=30)
                    ada15 = compute_adaece(p, lb, n_bins=15)
                    rec_s = {"ece_10": e10, "ece_15": e15, "ece_30": e30, "adaece_15": ada15}
                    accum[m_name].append(rec_s)
                    subset_rows.append({
                        "model": model_key,
                        "seed": seed,
                        "method": m_name,
                        "corruption": c_name,
                        "severity": sev,
                        **rec_s,
                    })

            for m_name in METHODS:
                df_m = pd.DataFrame(accum[m_name])
                per_seed_rows.append({
                    "model": model_key,
                    "architecture": arch_label,
                    "seed": seed,
                    "method": m_name,
                    "ece_10": float(df_m["ece_10"].mean()),
                    "ece_15": float(df_m["ece_15"].mean()),
                    "ece_30": float(df_m["ece_30"].mean()),
                    "adaece_15": float(df_m["adaece_15"].mean()),
                })

            print(f"  [OK] {run_id:16s} | computed ECE-10, ECE-15, ECE-30, AdaECE-15 across 11 methods x 75 subsets", flush=True)

    ps_df = pd.DataFrame(per_seed_rows)
    sub_df = pd.DataFrame(subset_rows)

    agg_rows: List[Dict[str, Any]] = []
    corr_rows: List[Dict[str, Any]] = []

    for model_key, arch_label in MODELS:
        arch_rows: List[Dict[str, Any]] = []
        for m_name in METHODS:
            sub = ps_df[(ps_df["model"] == model_key) & (ps_df["method"] == m_name)]
            rec: Dict[str, Any] = {
                "model": model_key,
                "architecture": arch_label,
                "method": m_name,
                "n_seeds": len(SEEDS),
            }
            for col in ["ece_10", "ece_15", "ece_30", "adaece_15"]:
                rec[f"{col}_mean"] = round(float(sub[col].mean()), 5)
                rec[f"{col}_std"] = round(float(sub[col].std(ddof=1)), 5)
            rec["max_abs_diff_vs_ece15"] = round(
                max(
                    abs(rec["ece_10_mean"] - rec["ece_15_mean"]),
                    abs(rec["ece_30_mean"] - rec["ece_15_mean"]),
                    abs(rec["adaece_15_mean"] - rec["ece_15_mean"]),
                ),
                5,
            )
            arch_rows.append(rec)

        adf = pd.DataFrame(arch_rows)
        for col in ["ece_10", "ece_15", "ece_30", "adaece_15"]:
            adf[f"rank_{col}"] = adf[f"{col}_mean"].rank(method="min").astype(int)
        agg_rows.extend(adf.to_dict(orient="records"))

        sub_arch = sub_df[sub_df["model"] == model_key]
        for alt_col in ["ece_10", "ece_30", "adaece_15"]:
            rho_m, _ = spearmanr(adf["ece_15_mean"], adf[f"{alt_col}_mean"])
            tau_m, _ = kendalltau(adf["ece_15_mean"], adf[f"{alt_col}_mean"])
            rho_all, _ = spearmanr(sub_arch["ece_15"], sub_arch[alt_col])
            mad_all = float(np.mean(np.abs(sub_arch[alt_col] - sub_arch["ece_15"])))
            corr_rows.append({
                "model": model_key,
                "architecture": arch_label,
                "comparison": f"ece_15_vs_{alt_col}",
                "method_level_spearman": round(float(rho_m), 5),
                "method_level_kendall": round(float(tau_m), 5),
                "subset_level_spearman": round(float(rho_all), 5),
                "subset_level_mad": round(mad_all, 5),
            })

    agg_df = pd.DataFrame(agg_rows)
    corr_df = pd.DataFrame(corr_rows)
    agg_df.to_csv(tables_dir / "week4_step2_bins_summary.csv", index=False)
    corr_df.to_csv(tables_dir / "week4_step2_bins_rank_corr.csv", index=False)

    print("\n=== WEEK 4 STEP 2: ECE BIN COUNT & ADAECE SENSITIVITY (3-SEED MEAN) ===")
    print(
        agg_df[
            ["model", "method", "ece_10_mean", "ece_15_mean", "ece_30_mean", "adaece_15_mean", "rank_ece_10", "rank_ece_15", "rank_ece_30", "rank_adaece_15"]
        ].to_string(index=False)
    )
    print("\n=== RANK STABILITY CORRELATIONS (ECE-15 vs ALTERNATIVES) ===")
    print(corr_df.to_string(index=False))


if __name__ == "__main__":
    main()
