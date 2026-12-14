from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.shift_baselines import split_oracle_ts_predict
from src.evaluation.metrics import evaluate_all_metrics, paired_bootstrap_delta, softmax_np
from src.utils.repro import get_all_corruptions, get_corruption_to_category, load_config


MODELS = [
    ("resnet50", "ResNet-50 (CNN)"),
    ("wrn28_10", "WideResNet-28-10 (Wide CNN)"),
    ("vit_small", "ViT-Small/16 (Transformer)"),
]
SEEDS = [42, 43, 44]


def main() -> None:
    cfg = load_config()
    n_bins = int(cfg["evaluation"]["ece_bins"])
    n_boot = int(cfg["evaluation"]["bootstrap_samples"])
    boot_seed = int(cfg["evaluation"]["bootstrap_seed"])
    ci_level = float(cfg["evaluation"]["ci_level"])
    all_corrs = get_all_corruptions(cfg)
    corr_to_cat = get_corruption_to_category(cfg)
    severities = cfg["corruptions"]["severities"]

    cache_root = ROOT / cfg["paths"]["cache_dir"]
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"

    rows: List[Dict[str, Any]] = []
    per_seed_summary: List[Dict[str, Any]] = []

    for model_key, arch_label in MODELS:
        for seed in SEEDS:
            run_id = f"{model_key}_seed{seed}"
            cdir = cache_root / run_id
            mdf = pd.read_csv(tables_dir / f"{run_id}_metrics.csv")
            orc_df = mdf[mdf["method"] == "oracle_ts"].set_index(["corruption", "severity"])

            subsets = [("clean", "clean", 0, cdir / "clean_test.npz")]
            for c in all_corrs:
                for sev in severities:
                    subsets.append((c, corr_to_cat[c], sev, cdir / "cifar10c" / f"{c}_s{sev}.npz"))

            shift_rows: List[Dict[str, Any]] = []
            clean_rec: Dict[str, Any] = {}

            for c, cat, sev, fp in subsets:
                d = np.load(fp)
                logits = d["logits"].astype(np.float64)
                labels = d["labels"].astype(np.int64)
                p_raw = softmax_np(logits, 1.0)
                p_split, t_info = split_oracle_ts_predict(logits, labels, seed=boot_seed)

                met = evaluate_all_metrics(p_split, labels, n_bins=n_bins)
                boot_raw = paired_bootstrap_delta(
                    p_split, p_raw, labels, n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
                )
                orc_row = orc_df.loc[(c, sev)]
                rec = {
                    "model": model_key,
                    "architecture": arch_label,
                    "seed": seed,
                    "category": cat,
                    "corruption": c,
                    "severity": sev,
                    "method": "split_oracle_ts",
                    **t_info,
                    "t_oracle_full": float(orc_row["t_applied"]),
                    "t_abs_gap_vs_full": abs(float(t_info["t_applied"]) - float(orc_row["t_applied"])),
                    "ece_gap_vs_full": float(met["ece"]) - float(orc_row["ece"]),
                    "brier_gap_vs_full": float(met["brier"]) - float(orc_row["brier"]),
                    "nll_gap_vs_full": float(met["nll"]) - float(orc_row["nll"]),
                    **met,
                    **boot_raw,
                }
                rows.append(rec)
                if sev == 0:
                    clean_rec = rec
                else:
                    shift_rows.append(rec)

            sdf = pd.DataFrame(shift_rows)
            s5 = sdf[sdf["severity"] == 5]
            per_seed_summary.append({
                "model": model_key,
                "architecture": arch_label,
                "seed": seed,
                "t_fold_abs_diff": float(sdf["t_fold_abs_diff"].mean()),
                "t_abs_gap_vs_full": float(sdf["t_abs_gap_vs_full"].mean()),
                "ece_gap_vs_full": float(sdf["ece_gap_vs_full"].mean()),
                "nll_gap_vs_full": float(sdf["nll_gap_vs_full"].mean()),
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
                f"  [OK] {run_id:16s} | clean_ece={clean_rec['ece']:.4f} | shift_ece={sdf['ece'].mean():.4f} "
                f"(gap_vs_full={sdf['ece_gap_vs_full'].mean():+.5f}) | shift_nll={sdf['nll'].mean():.4f} "
                f"(gap_vs_full={sdf['nll_gap_vs_full'].mean():+.5f}) | |T_A-T_B|={sdf['t_fold_abs_diff'].mean():.4f}"
            )

    full_df = pd.DataFrame(rows)
    full_df.to_csv(tables_dir / "week3_step4_split_oracle_metrics.csv", index=False)

    ps_df = pd.DataFrame(per_seed_summary)
    agg_rows = []
    for model_key, arch_label in MODELS:
        sub = ps_df[ps_df["model"] == model_key]
        rec: Dict[str, Any] = {
            "model": model_key,
            "architecture": arch_label,
            "method": "split_oracle_ts",
            "n_seeds": len(SEEDS),
        }
        for col in [
            "t_fold_abs_diff",
            "t_abs_gap_vs_full",
            "ece_gap_vs_full",
            "nll_gap_vs_full",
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
    agg_df.to_csv(tables_dir / "week3_step4_split_oracle_summary.csv", index=False)

    print("\n=== WEEK 3 STEP 4: 50/50 SPLIT ORACLE TS (LEAK-FREE) — 3-SEED MEAN ± STD ===")
    print(
        agg_df[
            [
                "model",
                "clean_ece_mean",
                "shift_ece_mean",
                "shift_ece_std",
                "ece_gap_vs_full_mean",
                "shift_nll_mean",
                "nll_gap_vs_full_mean",
                "t_fold_abs_diff_mean",
                "total_ece_inv_225",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
