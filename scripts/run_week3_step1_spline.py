from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.methods import TemperatureScaler
from src.calibration.shift_baselines import SplineCalibrator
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
            cal = np.load(cdir / "cal_5k.npz")
            cal_logits = cal["logits"].astype(np.float64)
            cal_labels = cal["labels"].astype(np.int64)

            spline_cal = SplineCalibrator(n_knots=6, c_reg=10.0).fit(cal_logits, cal_labels)
            ts_cal = TemperatureScaler(beta=0.0).fit(cal_logits, cal_labels)

            subsets = [("clean", "clean", 0, cdir / "clean_test.npz")]
            for c in all_corrs:
                for sev in severities:
                    subsets.append((c, corr_to_cat[c], sev, cdir / "cifar10c" / f"{c}_s{sev}.npz"))

            worse_ts_nll_ci = 0
            shift_rows = []
            clean_rec = None

            for c, cat, sev, fp in subsets:
                d = np.load(fp)
                logits = d["logits"].astype(np.float64)
                labels = d["labels"].astype(np.int64)
                p_raw = softmax_np(logits, 1.0)
                p_ts = ts_cal.predict_proba(logits)
                p_spl = spline_cal.predict_proba(logits)

                met = evaluate_all_metrics(p_spl, labels, n_bins=n_bins)
                boot_raw = paired_bootstrap_delta(
                    p_spl, p_raw, labels, n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
                )
                if sev > 0:
                    boot_ts = paired_bootstrap_delta(
                        p_spl, p_ts, labels, n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
                    )
                    if boot_ts["inversion_nll_confirmed"]:
                        worse_ts_nll_ci += 1

                rec = {
                    "model": model_key,
                    "architecture": arch_label,
                    "seed": seed,
                    "category": cat,
                    "corruption": c,
                    "severity": sev,
                    "method": "spline",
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
                "clean_acc": float(clean_rec["accuracy"]),
                "s5_acc": float(s5["accuracy"].mean()),
                "clean_ece": float(clean_rec["ece"]),
                "shift_ece": float(sdf["ece"].mean()),
                "s5_ece": float(s5["ece"].mean()),
                "shift_brier": float(sdf["brier"].mean()),
                "shift_nll": float(sdf["nll"].mean()),
                "s5_nll": float(s5["nll"].mean()),
                "shift_auroc": float(sdf["miscls_auroc"].mean()),
                "confirmed_ece_inv": int(sdf["inversion_ece_confirmed"].sum()),
                "confirmed_brier_inv": int(sdf["inversion_brier_confirmed"].sum()),
                "confirmed_nll_inv": int(sdf["inversion_nll_confirmed"].sum()),
                "worse_than_ts_nll_ci95": int(worse_ts_nll_ci),
            })
            print(
                f"  [OK] {run_id:16s} | clean_ece={clean_rec['ece']:.4f} | shift_ece={sdf['ece'].mean():.4f} | "
                f"shift_brier={sdf['brier'].mean():.4f} | shift_nll={sdf['nll'].mean():.4f} | "
                f"inv(ECE/NLL)={int(sdf['inversion_ece_confirmed'].sum())}/{int(sdf['inversion_nll_confirmed'].sum())} | worse>TS(NLL)={worse_ts_nll_ci}/75"
            )

    full_df = pd.DataFrame(rows)
    full_df.to_csv(tables_dir / "week3_step1_spline_metrics.csv", index=False)

    ps_df = pd.DataFrame(per_seed_summary)
    agg_rows = []
    for model_key, arch_label in MODELS:
        sub = ps_df[ps_df["model"] == model_key]
        rec = {"model": model_key, "architecture": arch_label, "method": "spline", "n_seeds": len(SEEDS)}
        for col in ["clean_acc", "s5_acc", "clean_ece", "shift_ece", "s5_ece", "shift_brier", "shift_nll", "s5_nll", "shift_auroc"]:
            rec[f"{col}_mean"] = round(float(sub[col].mean()), 5)
            rec[f"{col}_std"] = round(float(sub[col].std(ddof=1)), 5)
        rec["total_ece_inv_225"] = int(sub["confirmed_ece_inv"].sum())
        rec["total_brier_inv_225"] = int(sub["confirmed_brier_inv"].sum())
        rec["total_nll_inv_225"] = int(sub["confirmed_nll_inv"].sum())
        rec["total_worse_ts_nll_225"] = int(sub["worse_than_ts_nll_ci95"].sum())
        agg_rows.append(rec)

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(tables_dir / "week3_step1_spline_summary.csv", index=False)

    print("\n=== WEEK 3 STEP 1: SPLINE CALIBRATION (GUPTA ET AL., ICLR 2021) — 3-SEED MEAN ± STD ===")
    print(
        agg_df[
            ["model", "clean_ece_mean", "shift_ece_mean", "shift_ece_std", "shift_brier_mean", "shift_nll_mean", "total_ece_inv_225", "total_nll_inv_225", "total_worse_ts_nll_225"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
