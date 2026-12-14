from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.shift_baselines import YuRegressionTS
from src.evaluation.metrics import evaluate_all_metrics, paired_bootstrap_delta, softmax_np
from src.utils.repro import load_config


MODELS = [
    ("resnet50", "ResNet-50 (CNN)"),
    ("wrn28_10", "WideResNet-28-10 (Wide CNN)"),
    ("vit_small", "ViT-Small/16 (Transformer)"),
]
SEEDS = [42, 43, 44]

YU_VARIANTS: List[Tuple[str, List[str]]] = [
    ("yu_linear_s_loco", ["shift_score_S"]),
    (
        "yu_mdts_multi_loco",
        ["mmd_norm", "d_z", "fallback_centroid_dist", "fallback_msp_drift", "fallback_ent_drift"],
    ),
]


def main() -> None:
    cfg = load_config()
    n_bins = int(cfg["evaluation"]["ece_bins"])
    n_boot = int(cfg["evaluation"]["bootstrap_samples"])
    boot_seed = int(cfg["evaluation"]["bootstrap_seed"])
    ci_level = float(cfg["evaluation"]["ci_level"])

    cache_root = ROOT / cfg["paths"]["cache_dir"]
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"

    rows: List[Dict[str, Any]] = []
    per_seed_summary: List[Dict[str, Any]] = []

    for model_key, arch_label in MODELS:
        for seed in SEEDS:
            run_id = f"{model_key}_seed{seed}"
            cdir = cache_root / run_id
            mdf = pd.read_csv(tables_dir / f"{run_id}_metrics.csv")
            orc_df = mdf[mdf["method"] == "oracle_ts"].copy()
            clean_meta = orc_df[orc_df["severity"] == 0].iloc[0]
            shift_meta = orc_df[orc_df["severity"] > 0].copy()
            present_cats = sorted(shift_meta["category"].unique().tolist())

            subset_data: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            clean_npz = np.load(cdir / "clean_test.npz")
            clean_logits = clean_npz["logits"].astype(np.float64)
            clean_labels = clean_npz["labels"].astype(np.int64)
            clean_p_raw = softmax_np(clean_logits, 1.0)

            for _, srow in shift_meta.iterrows():
                c_name = str(srow["corruption"])
                sev = int(srow["severity"])
                d = np.load(cdir / "cifar10c" / f"{c_name}_s{sev}.npz")
                lg = d["logits"].astype(np.float64)
                lb = d["labels"].astype(np.int64)
                subset_data[(c_name, sev)] = (lg, lb, softmax_np(lg, 1.0))

            for variant_name, feat_cols in YU_VARIANTS:
                shift_rows: List[Dict[str, Any]] = []

                for held_out_cat in present_cats:
                    tr = shift_meta[shift_meta["category"] != held_out_cat]
                    te = shift_meta[shift_meta["category"] == held_out_cat]

                    x_tr = tr[feat_cols].to_numpy(dtype=np.float64)
                    y_tr = tr["t_applied"].to_numpy(dtype=np.float64)
                    reg = YuRegressionTS().fit(x_tr, y_tr)

                    for _, trow in te.iterrows():
                        c_name = str(trow["corruption"])
                        sev = int(trow["severity"])
                        cat = str(trow["category"])
                        x_te = trow[feat_cols].to_numpy(dtype=np.float64)
                        t_eff = reg.effective_temperature(x_te)

                        lg, lb, p_raw = subset_data[(c_name, sev)]
                        p_yu = softmax_np(lg, temperature=t_eff)
                        met = evaluate_all_metrics(p_yu, lb, n_bins=n_bins)
                        boot = paired_bootstrap_delta(
                            p_yu, p_raw, lb, n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
                        )
                        rec = {
                            "model": model_key,
                            "architecture": arch_label,
                            "seed": seed,
                            "category": cat,
                            "corruption": c_name,
                            "severity": sev,
                            "method": variant_name,
                            "t_applied": t_eff,
                            "t_oracle": float(trow["t_applied"]),
                            "ridge_alpha": reg.selected_alpha,
                            **met,
                            **boot,
                        }
                        rows.append(rec)
                        shift_rows.append(rec)

                x_all = shift_meta[feat_cols].to_numpy(dtype=np.float64)
                y_all = shift_meta["t_applied"].to_numpy(dtype=np.float64)
                full_reg = YuRegressionTS().fit(x_all, y_all)
                t_clean = full_reg.effective_temperature(clean_meta[feat_cols].to_numpy(dtype=np.float64))
                p_clean = softmax_np(clean_logits, temperature=t_clean)
                met_clean = evaluate_all_metrics(p_clean, clean_labels, n_bins=n_bins)
                boot_clean = paired_bootstrap_delta(
                    p_clean, clean_p_raw, clean_labels, n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
                )
                clean_rec = {
                    "model": model_key,
                    "architecture": arch_label,
                    "seed": seed,
                    "category": "clean",
                    "corruption": "clean",
                    "severity": 0,
                    "method": variant_name,
                    "t_applied": t_clean,
                    "t_oracle": float(clean_meta["t_applied"]),
                    "ridge_alpha": full_reg.selected_alpha,
                    **met_clean,
                    **boot_clean,
                }
                rows.append(clean_rec)

                sdf = pd.DataFrame(shift_rows)
                s5 = sdf[sdf["severity"] == 5]
                per_seed_summary.append({
                    "model": model_key,
                    "architecture": arch_label,
                    "seed": seed,
                    "method": variant_name,
                    "t_clean": float(t_clean),
                    "t_s5": float(s5["t_applied"].mean()),
                    "t_mae": float(np.mean(np.abs(sdf["t_applied"] - sdf["t_oracle"]))),
                    "clean_acc": float(clean_rec["accuracy"]),
                    "s5_acc": float(s5["accuracy"].mean()),
                    "clean_ece": float(clean_rec["ece"]),
                    "clean_ece_inv": int(clean_rec["inversion_ece_confirmed"]),
                    "shift_ece": float(sdf["ece"].mean()),
                    "s5_ece": float(s5["ece"].mean()),
                    "shift_brier": float(sdf["brier"].mean()),
                    "shift_nll": float(sdf["nll"].mean()),
                    "s5_nll": float(s5["nll"].mean()),
                    "shift_auroc": float(sdf["miscls_auroc"].mean()),
                    "confirmed_ece_inv": int(sdf["inversion_ece_confirmed"].sum()),
                    "confirmed_brier_inv": int(sdf["inversion_brier_confirmed"].sum()),
                    "confirmed_nll_inv": int(sdf["inversion_nll_confirmed"].sum()),
                })
                print(
                    f"  [OK] {run_id:16s} | {variant_name:18s} | T_clean={t_clean:.3f} T_s5={s5['t_applied'].mean():.3f} | "
                    f"clean_ece={clean_rec['ece']:.4f} (inv={int(clean_rec['inversion_ece_confirmed'])}) | "
                    f"shift_ece={sdf['ece'].mean():.4f} s5_ece={s5['ece'].mean():.4f} | "
                    f"shift_nll={sdf['nll'].mean():.4f} | "
                    f"inv(ECE/Brier/NLL)={int(sdf['inversion_ece_confirmed'].sum())}/{int(sdf['inversion_brier_confirmed'].sum())}/{int(sdf['inversion_nll_confirmed'].sum())}"
                )

    full_df = pd.DataFrame(rows)
    full_df.to_csv(tables_dir / "week3_step3_yu_metrics.csv", index=False)

    ps_df = pd.DataFrame(per_seed_summary)
    agg_rows = []
    for variant_name, _ in YU_VARIANTS:
        for model_key, arch_label in MODELS:
            sub = ps_df[(ps_df["model"] == model_key) & (ps_df["method"] == variant_name)]
            rec: Dict[str, Any] = {
                "model": model_key,
                "architecture": arch_label,
                "method": variant_name,
                "n_seeds": len(SEEDS),
            }
            for col in [
                "t_clean",
                "t_s5",
                "t_mae",
                "clean_acc",
                "s5_acc",
                "clean_ece",
                "shift_ece",
                "s5_ece",
                "shift_brier",
                "shift_nll",
                "s5_nll",
                "shift_auroc",
            ]:
                rec[f"{col}_mean"] = round(float(sub[col].mean()), 5)
                rec[f"{col}_std"] = round(float(sub[col].std(ddof=1)), 5)
            rec["clean_ece_inv_3"] = int(sub["clean_ece_inv"].sum())
            rec["total_ece_inv_225"] = int(sub["confirmed_ece_inv"].sum())
            rec["total_brier_inv_225"] = int(sub["confirmed_brier_inv"].sum())
            rec["total_nll_inv_225"] = int(sub["confirmed_nll_inv"].sum())
            agg_rows.append(rec)

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(tables_dir / "week3_step3_yu_summary.csv", index=False)

    print("\n=== WEEK 3 STEP 3: YU ET AL. (ICML 2022) MULTI-DOMAIN REGRESSION TS — 3-SEED MEAN ± STD ===")
    print(
        agg_df[
            [
                "method",
                "model",
                "t_clean_mean",
                "clean_ece_mean",
                "clean_ece_inv_3",
                "shift_ece_mean",
                "shift_ece_std",
                "s5_ece_mean",
                "shift_brier_mean",
                "shift_nll_mean",
                "total_ece_inv_225",
                "total_brier_inv_225",
                "total_nll_inv_225",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
