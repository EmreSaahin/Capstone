from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.methods import (
    EnsembleTemperatureScaler,
    MulticlassIsotonicCalibrator,
    TemperatureScaler,
)
from src.calibration.shift_baselines import SplineCalibrator
from src.calibration.tg_sac import ShiftAdaptiveTemperatureGate, ShiftDetector
from src.evaluation.metrics import evaluate_all_metrics, softmax_np
from src.utils.repro import load_config


MODELS = [
    ("resnet50", "ResNet-50 (CNN)"),
    ("wrn28_10", "WideResNet-28-10 (Wide CNN)"),
    ("vit_small", "ViT-Small/16 (Transformer)"),
]
SEEDS = [42, 43, 44]
NCAL_SIZES = [1000, 2000, 5000]
METHODS = ["ts", "ets", "isotonic_smooth", "spline", "tg_sac_v3_s_loco", "tg_sac_v3_ent_loco"]


def subsample_stratified(
    logits: np.ndarray,
    feats: np.ndarray,
    labels: np.ndarray,
    n_cal: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n_cal >= len(labels):
        return logits, feats, labels
    sss = StratifiedShuffleSplit(n_splits=1, train_size=int(n_cal), random_state=int(seed))
    idx, _ = next(sss.split(logits, labels))
    idx = np.sort(idx)
    return logits[idx], feats[idx], labels[idx]


def main() -> None:
    cfg = load_config()
    n_bins = int(cfg["evaluation"]["ece_bins"])
    ref_bs = int(cfg["tg_sac"]["ref_batch_size"])
    lambda_drift = float(cfg["tg_sac"]["lambda_drift"])
    cache_root = ROOT / cfg["paths"]["cache_dir"]
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"

    per_seed_rows: List[Dict[str, Any]] = []

    for model_key, arch_label in MODELS:
        for seed in SEEDS:
            run_id = f"{model_key}_seed{seed}"
            cdir = cache_root / run_id
            cal_npz = np.load(cdir / "cal_5k.npz")
            cal_logits_all = cal_npz["logits"].astype(np.float64)
            cal_feats_all = cal_npz["features"].astype(np.float64)
            cal_labels_all = cal_npz["labels"].astype(np.int64)

            mdf = pd.read_csv(tables_dir / f"{run_id}_metrics.csv")
            orc_df = mdf[mdf["method"] == "oracle_ts"].copy()
            raw_df = mdf[mdf["method"] == "raw"].set_index(["corruption", "severity"])
            clean_orc = orc_df[orc_df["severity"] == 0].iloc[0]
            shift_orc = orc_df[orc_df["severity"] > 0].copy()
            present_cats = sorted(shift_orc["category"].unique().tolist())

            clean_npz = np.load(cdir / "clean_test.npz")
            clean_logits = clean_npz["logits"].astype(np.float64)
            clean_feats = clean_npz["features"].astype(np.float64)
            clean_labels = clean_npz["labels"].astype(np.int64)

            shift_items: List[Dict[str, Any]] = []
            for _, srow in shift_orc.iterrows():
                c_name = str(srow["corruption"])
                sev = int(srow["severity"])
                cat = str(srow["category"])
                d = np.load(cdir / "cifar10c" / f"{c_name}_s{sev}.npz")
                shift_items.append({
                    "corruption": c_name,
                    "severity": sev,
                    "category": cat,
                    "logits": d["logits"].astype(np.float64),
                    "features": d["features"].astype(np.float64),
                    "labels": d["labels"].astype(np.int64),
                    "t_oracle": float(srow["t_applied"]),
                    "raw_ece": float(raw_df.loc[(c_name, sev), "ece"]),
                    "s_5k": float(srow["shift_score_S"]),
                    "ent_5k": float(srow["fallback_ent_drift"]),
                })

            for n_cal in NCAL_SIZES:
                cal_lg, cal_ft, cal_lb = subsample_stratified(
                    cal_logits_all, cal_feats_all, cal_labels_all, n_cal, seed=42
                )
                ts_cal = TemperatureScaler(beta=0.0).fit(cal_lg, cal_lb)
                ets_cal = EnsembleTemperatureScaler().fit(cal_lg, cal_lb)
                iso_cal = MulticlassIsotonicCalibrator().fit(cal_lg, cal_lb)
                spl_cal = SplineCalibrator().fit(cal_lg, cal_lb)

                if n_cal == 5000:
                    clean_s = float(clean_orc["shift_score_S"])
                    clean_ent = float(clean_orc["fallback_ent_drift"])
                    sig_map = {
                        (it["corruption"], it["severity"]): (it["s_5k"], it["ent_5k"])
                        for it in shift_items
                    }
                else:
                    det = ShiftDetector(ref_batch_size=ref_bs, lambda_drift=lambda_drift, seed=42).fit(cal_ft, cal_lg)
                    c_sc = det.score_subset(clean_feats, clean_logits)
                    clean_s = float(c_sc["shift_score_S"])
                    clean_ent = float(c_sc["fallback_ent_drift"])
                    sig_map = {}
                    for it in shift_items:
                        sc = det.score_subset(it["features"], it["logits"])
                        sig_map[(it["corruption"], it["severity"])] = (
                            float(sc["shift_score_S"]),
                            float(sc["fallback_ent_drift"]),
                        )

                v3_s_temps: Dict[Tuple[str, int], float] = {}
                v3_ent_temps: Dict[Tuple[str, int], float] = {}
                for held_out_cat in present_cats:
                    tr_items = [it for it in shift_items if it["category"] != held_out_cat]
                    te_items = [it for it in shift_items if it["category"] == held_out_cat]
                    t_orc_tr = np.array([it["t_oracle"] for it in tr_items], dtype=np.float64)
                    u_s_tr = np.array([sig_map[(it["corruption"], it["severity"])][0] for it in tr_items], dtype=np.float64)
                    u_e_tr = np.array([sig_map[(it["corruption"], it["severity"])][1] for it in tr_items], dtype=np.float64)

                    g_s = ShiftAdaptiveTemperatureGate().fit(u_s_tr, t_orc_tr, ts_cal.temperature)
                    g_e = ShiftAdaptiveTemperatureGate().fit(u_e_tr, t_orc_tr, ts_cal.temperature)
                    for it in te_items:
                        key = (it["corruption"], it["severity"])
                        v3_s_temps[key] = g_s.effective_temperature(sig_map[key][0], ts_cal.temperature)
                        v3_ent_temps[key] = g_e.effective_temperature(sig_map[key][1], ts_cal.temperature)

                t_orc_all = np.array([it["t_oracle"] for it in shift_items], dtype=np.float64)
                u_s_all = np.array([sig_map[(it["corruption"], it["severity"])][0] for it in shift_items], dtype=np.float64)
                u_e_all = np.array([sig_map[(it["corruption"], it["severity"])][1] for it in shift_items], dtype=np.float64)
                full_gs = ShiftAdaptiveTemperatureGate().fit(u_s_all, t_orc_all, ts_cal.temperature)
                full_ge = ShiftAdaptiveTemperatureGate().fit(u_e_all, t_orc_all, ts_cal.temperature)
                t_clean_s = full_gs.effective_temperature(clean_s, ts_cal.temperature)
                t_clean_ent = full_ge.effective_temperature(clean_ent, ts_cal.temperature)

                clean_probs = {
                    "ts": ts_cal.predict_proba(clean_logits),
                    "ets": ets_cal.predict_proba(clean_logits),
                    "isotonic_smooth": iso_cal.predict_proba(clean_logits, smooth_eps=1e-3),
                    "spline": spl_cal.predict_proba(clean_logits),
                    "tg_sac_v3_s_loco": softmax_np(clean_logits, temperature=t_clean_s),
                    "tg_sac_v3_ent_loco": softmax_np(clean_logits, temperature=t_clean_ent),
                }
                clean_mets = {m: evaluate_all_metrics(p, clean_labels, n_bins=n_bins) for m, p in clean_probs.items()}

                method_shift_accum: Dict[str, List[Dict[str, float]]] = {m: [] for m in METHODS}
                for it in shift_items:
                    key = (it["corruption"], it["severity"])
                    lg = it["logits"]
                    lb = it["labels"]
                    p_dict = {
                        "ts": ts_cal.predict_proba(lg),
                        "ets": ets_cal.predict_proba(lg),
                        "isotonic_smooth": iso_cal.predict_proba(lg, smooth_eps=1e-3),
                        "spline": spl_cal.predict_proba(lg),
                        "tg_sac_v3_s_loco": softmax_np(lg, temperature=v3_s_temps[key]),
                        "tg_sac_v3_ent_loco": softmax_np(lg, temperature=v3_ent_temps[key]),
                    }
                    for m_name, probs in p_dict.items():
                        met = evaluate_all_metrics(probs, lb, n_bins=n_bins)
                        met["severity"] = float(it["severity"])
                        met["worse_raw"] = float(met["ece"] > it["raw_ece"])
                        method_shift_accum[m_name].append(met)

                for m_name in METHODS:
                    sdf = pd.DataFrame(method_shift_accum[m_name])
                    s5 = sdf[sdf["severity"] == 5]
                    per_seed_rows.append({
                        "model": model_key,
                        "architecture": arch_label,
                        "seed": seed,
                        "n_cal": n_cal,
                        "method": m_name,
                        "t_id": float(ts_cal.temperature),
                        "clean_ece": float(clean_mets[m_name]["ece"]),
                        "clean_nll": float(clean_mets[m_name]["nll"]),
                        "shift_ece": float(sdf["ece"].mean()),
                        "s5_ece": float(s5["ece"].mean()),
                        "shift_brier": float(sdf["brier"].mean()),
                        "shift_nll": float(sdf["nll"].mean()),
                        "s5_nll": float(s5["nll"].mean()),
                        "shift_auroc": float(sdf["miscls_auroc"].mean()),
                        "worse_raw_count": int(sdf["worse_raw"].sum()),
                    })

            print(f"  [OK] {run_id:16s} | completed N_cal in {NCAL_SIZES}")

    ps_df = pd.DataFrame(per_seed_rows)
    ps_df.to_csv(tables_dir / "week4_step1_ncal_metrics.csv", index=False)

    agg_rows: List[Dict[str, Any]] = []
    for model_key, arch_label in MODELS:
        for m_name in METHODS:
            base_5k = ps_df[(ps_df["model"] == model_key) & (ps_df["method"] == m_name) & (ps_df["n_cal"] == 5000)]
            base_clean_ece = float(base_5k["clean_ece"].mean())
            base_shift_ece = float(base_5k["shift_ece"].mean())
            base_shift_nll = float(base_5k["shift_nll"].mean())

            for n_cal in NCAL_SIZES:
                sub = ps_df[(ps_df["model"] == model_key) & (ps_df["method"] == m_name) & (ps_df["n_cal"] == n_cal)]
                rec: Dict[str, Any] = {
                    "model": model_key,
                    "architecture": arch_label,
                    "method": m_name,
                    "n_cal": n_cal,
                    "n_seeds": len(SEEDS),
                }
                for col in ["t_id", "clean_ece", "clean_nll", "shift_ece", "s5_ece", "shift_brier", "shift_nll", "s5_nll", "shift_auroc"]:
                    rec[f"{col}_mean"] = round(float(sub[col].mean()), 5)
                    rec[f"{col}_std"] = round(float(sub[col].std(ddof=1)), 5)
                rec["delta_clean_ece_vs_5k"] = round(float(sub["clean_ece"].mean()) - base_clean_ece, 5)
                rec["delta_shift_ece_vs_5k"] = round(float(sub["shift_ece"].mean()) - base_shift_ece, 5)
                rec["delta_shift_nll_vs_5k"] = round(float(sub["shift_nll"].mean()) - base_shift_nll, 5)
                rec["total_worse_raw_225"] = int(sub["worse_raw_count"].sum())
                agg_rows.append(rec)

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(tables_dir / "week4_step1_ncal_summary.csv", index=False)

    print("\n=== WEEK 4 STEP 1: CALIBRATION SET SIZE ABLATION (N_cal in {1000, 2000, 5000}) — 3-SEED MEAN ===")
    print(
        agg_df[
            [
                "model",
                "method",
                "n_cal",
                "clean_ece_mean",
                "delta_clean_ece_vs_5k",
                "shift_ece_mean",
                "delta_shift_ece_vs_5k",
                "shift_nll_mean",
                "delta_shift_nll_vs_5k",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
