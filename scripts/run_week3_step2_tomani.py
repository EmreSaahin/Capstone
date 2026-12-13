from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.shift_baselines import TomaniPerturbationCalibrator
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
            pert = np.load(cdir / "tomani_val_perturbed.npz")

            tomani = TomaniPerturbationCalibrator().fit(
                cal["logits"].astype(np.float64),
                cal["labels"].astype(np.int64),
                pert["logits"].astype(np.float64),
                pert["labels"].astype(np.int64),
            )

            subsets = [("clean", "clean", 0, cdir / "clean_test.npz")]
            for c in all_corrs:
                for sev in severities:
                    subsets.append((c, corr_to_cat[c], sev, cdir / "cifar10c" / f"{c}_s{sev}.npz"))

            shift_rows = []
            clean_rec = None

            for c, cat, sev, fp in subsets:
                d = np.load(fp)
                logits = d["logits"].astype(np.float64)
                labels = d["labels"].astype(np.int64)
                p_raw = softmax_np(logits, 1.0)
                p_tom = tomani.predict_proba(logits)

                met = evaluate_all_metrics(p_tom, labels, n_bins=n_bins)
                boot_raw = paired_bootstrap_delta(
                    p_tom, p_raw, labels, n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
                )
                rec = {
                    "model": model_key,
                    "architecture": arch_label,
                    "seed": seed,
                    "category": cat,
                    "corruption": c,
                    "severity": sev,
                    "method": "tomani_pert_ts",
                    "t_applied": tomani.temperature,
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
                "t_tomani": float(tomani.temperature),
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
                f"  [OK] {run_id:16s} | T_tomani={tomani.temperature:.4f} | clean_ece={clean_rec['ece']:.4f} (inv={int(clean_rec['inversion_ece_confirmed'])}) | "
                f"shift_ece={sdf['ece'].mean():.4f} | shift_brier={sdf['brier'].mean():.4f} | shift_nll={sdf['nll'].mean():.4f} | "
                f"inv(ECE/Brier/NLL)={int(sdf['inversion_ece_confirmed'].sum())}/{int(sdf['inversion_brier_confirmed'].sum())}/{int(sdf['inversion_nll_confirmed'].sum())}"
            )

    full_df = pd.DataFrame(rows)
    full_df.to_csv(tables_dir / "week3_step2_tomani_metrics.csv", index=False)

    ps_df = pd.DataFrame(per_seed_summary)
    agg_rows = []
    for model_key, arch_label in MODELS:
        sub = ps_df[ps_df["model"] == model_key]
        rec = {"model": model_key, "architecture": arch_label, "method": "tomani_pert_ts", "n_seeds": len(SEEDS)}
        for col in ["t_tomani", "clean_acc", "s5_acc", "clean_ece", "shift_ece", "s5_ece", "shift_brier", "shift_nll", "s5_nll", "shift_auroc"]:
            rec[f"{col}_mean"] = round(float(sub[col].mean()), 5)
            rec[f"{col}_std"] = round(float(sub[col].std(ddof=1)), 5)
        rec["clean_ece_inv_3"] = int(sub["clean_ece_inv"].sum())
        rec["total_ece_inv_225"] = int(sub["confirmed_ece_inv"].sum())
        rec["total_brier_inv_225"] = int(sub["confirmed_brier_inv"].sum())
        rec["total_nll_inv_225"] = int(sub["confirmed_nll_inv"].sum())
        agg_rows.append(rec)

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(tables_dir / "week3_step2_tomani_summary.csv", index=False)

    print("\n=== WEEK 3 STEP 2: TOMANI ET AL. (CVPR 2021) PERTURBATION TS — 3-SEED MEAN ± STD ===")
    print(
        agg_df[
            ["model", "t_tomani_mean", "clean_ece_mean", "clean_ece_inv_3", "shift_ece_mean", "shift_ece_std", "shift_brier_mean", "shift_nll_mean", "total_ece_inv_225", "total_brier_inv_225"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
