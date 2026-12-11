from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.methods import (
    EnsembleTemperatureScaler,
    MulticlassIsotonicCalibrator,
    TemperatureScaler,
    fit_oracle_ts,
)
from src.calibration.tg_sac import (
    InversionGate,
    ShiftAdaptiveTemperatureGate,
    ShiftDetector,
    select_dual_regularized_temperature,
)
from src.evaluation.metrics import (
    cluster_bootstrap_spearman,
    evaluate_all_metrics,
    paired_bootstrap_delta,
    softmax_np,
)
from src.utils.repro import get_all_corruptions, get_corruption_to_category, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate calibration inversion and TG-SAC (LOCO) from cached logits.")
    parser.add_argument("--model", type=str, required=True, choices=["resnet50", "wrn28_10", "vit_small"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=None, help="Override bootstrap resamples (default 1000).")
    args = parser.parse_args()

    cfg = load_config()
    n_bins = int(cfg["evaluation"]["ece_bins"])
    n_boot = args.n_boot if args.n_boot is not None else int(cfg["evaluation"]["bootstrap_samples"])
    boot_seed = int(cfg["evaluation"]["bootstrap_seed"])
    ci_level = float(cfg["evaluation"]["ci_level"])
    iso_smooth_eps = 1e-3

    run_id = f"{args.model}_seed{args.seed}"
    cache_dir = ROOT / cfg["paths"]["cache_dir"] / run_id
    c10c_dir = cache_dir / "cifar10c"
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Running Calibration & TG-SAC v3 Evaluation for {run_id} (B={n_boot} bootstrap) ===")

    cal_data = np.load(cache_dir / "cal_5k.npz")
    cal_logits = cal_data["logits"].astype(np.float64)
    cal_feats = cal_data["features"].astype(np.float64)
    cal_labels = cal_data["labels"].astype(np.int64)
    cal_t_mask = cal_data["cal_t_mask"].astype(bool)
    cal_beta_mask = cal_data["cal_beta_mask"].astype(bool)

    test_data = np.load(cache_dir / "clean_test.npz")
    test_logits = test_data["logits"].astype(np.float64)
    test_feats = test_data["features"].astype(np.float64)
    test_labels = test_data["labels"].astype(np.int64)

    print("[1/5] Fitting post-hoc baselines on 5k clean hold-out set...")
    ts_cal = TemperatureScaler(beta=0.0).fit(cal_logits, cal_labels)
    ets_cal = EnsembleTemperatureScaler().fit(cal_logits, cal_labels)
    iso_cal = MulticlassIsotonicCalibrator().fit(cal_logits, cal_labels)

    dual_reg = select_dual_regularized_temperature(
        cal_logits[cal_t_mask],
        cal_labels[cal_t_mask],
        cal_logits[cal_beta_mask],
        cal_labels[cal_beta_mask],
        beta_grid=cfg["tg_sac"]["beta_grid"],
        n_bins=n_bins,
    )
    best_beta_rec = dual_reg["best"]
    t_id_dual = float(best_beta_rec["temperature"])

    print(f"      TS (NLL, 5k): T = {ts_cal.temperature:.4f}")
    print(f"      ETS (Zhang 2020): T = {ets_cal.temperature:.4f}, weights = {[round(w, 3) for w in ets_cal.weights]}")
    print(f"      Dual-Reg (2.5k/2.5k): best beta = {best_beta_rec['beta']}, T_dual = {t_id_dual:.4f}")

    print("[2/5] Fitting Shift Detector (multi-scale RBF MMD + Logit-Norm z-score) on disjoint clean batches...")
    detector = ShiftDetector(
        ref_batch_size=int(cfg["tg_sac"]["ref_batch_size"]),
        lambda_drift=float(cfg["tg_sac"]["lambda_drift"]),
        seed=42,
    ).fit(cal_feats, cal_logits)

    corr_to_cat = get_corruption_to_category(cfg)
    all_corrs = get_all_corruptions(cfg)
    severities = cfg["corruptions"]["severities"]

    cached_subsets: List[tuple[str, int, Path]] = []
    for c in all_corrs:
        for s in severities:
            p = c10c_dir / f"{c}_s{s}.npz"
            if p.exists():
                cached_subsets.append((c, s, p))

    print(f"[3/5] Evaluating clean test + {len(cached_subsets)} cached CIFAR-10-C subsets (paired bootstrap B={n_boot})...")

    rows: List[Dict[str, Any]] = []
    subset_cache_mem: Dict[tuple[str, int], Dict[str, Any]] = {}
    iso_zero_fracs: List[float] = []
    iso_worse_ts_ci = 0
    iso_smooth_worse_ts_ci = 0

    def eval_single_subset(
        corruption: str,
        category: str,
        severity: int,
        logits: np.ndarray,
        feats: np.ndarray,
        labels: np.ndarray,
    ) -> Dict[str, Any]:
        nonlocal iso_worse_ts_ci, iso_smooth_worse_ts_ci
        shift_info = detector.score_subset(feats, logits)
        probs_raw = softmax_np(logits, temperature=1.0)
        probs_ts = ts_cal.predict_proba(logits)
        probs_ets = ets_cal.predict_proba(logits)
        probs_iso = iso_cal.predict_proba(logits)
        probs_iso_smooth = iso_cal.predict_proba(logits, smooth_eps=iso_smooth_eps)
        t_oracle, probs_oracle = fit_oracle_ts(logits, labels)

        if severity > 0:
            iso_zero_fracs.append(float(np.mean(probs_iso[np.arange(len(labels)), labels] < 1e-6)))
            b_iso_ts = paired_bootstrap_delta(
                probs_iso, probs_ts, labels, n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
            )
            b_isos_ts = paired_bootstrap_delta(
                probs_iso_smooth, probs_ts, labels, n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
            )
            if b_iso_ts["inversion_nll_confirmed"]:
                iso_worse_ts_ci += 1
            if b_isos_ts["inversion_nll_confirmed"]:
                iso_smooth_worse_ts_ci += 1

        method_probs = {
            "raw": probs_raw,
            "ts": probs_ts,
            "ets": probs_ets,
            "isotonic": probs_iso,
            "isotonic_smooth": probs_iso_smooth,
            "oracle_ts": probs_oracle,
        }

        ts_boot = None
        for m_name, probs in method_probs.items():
            met = evaluate_all_metrics(probs, labels, n_bins=n_bins)
            rec: Dict[str, Any] = {
                "model": args.model,
                "seed": args.seed,
                "category": category,
                "corruption": corruption,
                "severity": severity,
                "method": m_name,
                **met,
                **shift_info,
                "t_applied": (
                    1.0 if m_name == "raw"
                    else ts_cal.temperature if m_name == "ts"
                    else ets_cal.temperature if m_name == "ets"
                    else t_oracle if m_name == "oracle_ts"
                    else float("nan")
                ),
            }
            if m_name != "raw":
                boot = paired_bootstrap_delta(
                    probs, probs_raw, labels, n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
                )
                rec.update(boot)
                if m_name == "ts":
                    ts_boot = boot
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

        return {
            "category": category,
            "corruption": corruption,
            "severity": severity,
            "shift_info": shift_info,
            "t_oracle": float(t_oracle),
            "ts_delta_ece": ts_boot["delta_ece"] if ts_boot else 0.0,
            "ts_inversion_label": int(ts_boot["delta_ece"] > 0.0) if ts_boot else 0,
            "ts_inversion_confirmed": bool(ts_boot["inversion_ece_confirmed"]) if ts_boot else False,
            "logits": logits,
            "labels": labels,
            "probs_raw": probs_raw,
        }

    clean_info = eval_single_subset("clean", "clean", 0, test_logits, test_feats, test_labels)

    for c, s, path in tqdm(cached_subsets, desc="Evaluating subsets"):
        d = np.load(path)
        info = eval_single_subset(
            c,
            corr_to_cat[c],
            s,
            d["logits"].astype(np.float64),
            d["features"].astype(np.float64),
            d["labels"].astype(np.int64),
        )
        subset_cache_mem[(c, s)] = info

    print("[4/5] Running Strict Leave-One-Category-Out (LOCO) TG-SAC v2 and bidirectional v3...")
    present_cats = sorted({info["category"] for info in subset_cache_mem.values()})
    loco_gate_params: Dict[str, Dict[str, Any]] = {}
    loco_v3_params: Dict[str, Dict[str, Dict[str, float]]] = {}
    v3_signals = [
        ("tg_sac_v3_s_loco", "shift_score_S"),
        ("tg_sac_v3_ent_loco", "fallback_ent_drift"),
        ("tg_sac_v3_msp_loco", "fallback_msp_drift"),
    ]

    for held_out_cat in present_cats:
        train_items = [info for info in subset_cache_mem.values() if info["category"] != held_out_cat]
        test_items = [info for info in subset_cache_mem.values() if info["category"] == held_out_cat]

        s_train = np.array([it["shift_info"]["shift_score_S"] for it in train_items], dtype=np.float64)
        y_train = np.array([it["ts_inversion_label"] for it in train_items], dtype=np.int32)
        t_orc_train = np.array([it["t_oracle"] for it in train_items], dtype=np.float64)

        gate = InversionGate().fit(s_train, y_train)
        loco_gate_params[held_out_cat] = {
            "a": "inf" if np.isposinf(gate.a) else ("-inf" if np.isneginf(gate.a) else gate.a),
            "b": gate.b,
            "tau_inv": "inf" if np.isposinf(gate.tau_inv) else ("-inf" if np.isneginf(gate.tau_inv) else gate.tau_inv),
            "sigma": gate.sigma,
            "train_subsets": len(train_items),
            "train_inversions": int(np.sum(y_train)),
        }

        loco_v3_params[held_out_cat] = {}
        v3_gates: Dict[str, ShiftAdaptiveTemperatureGate] = {}
        for m_tag, sig_key in v3_signals:
            u_tr = np.array([it["shift_info"][sig_key] for it in train_items], dtype=np.float64)
            v3_gate = ShiftAdaptiveTemperatureGate().fit(u_tr, t_orc_train, ts_cal.temperature)
            v3_gates[m_tag] = v3_gate
            loco_v3_params[held_out_cat][m_tag] = {
                "signal": sig_key,
                "w": round(v3_gate.w, 6),
                "kappa": round(v3_gate.kappa, 6),
            }

        for it in test_items:
            s_val = it["shift_info"]["shift_score_S"]
            for tag, base_t in [("tg_sac_loco", ts_cal.temperature), ("tg_sac_dual_loco", t_id_dual)]:
                t_eff, alpha_val = gate.effective_temperature(s_val, base_t)
                probs_tg = softmax_np(it["logits"], temperature=t_eff)
                met = evaluate_all_metrics(probs_tg, it["labels"], n_bins=n_bins)
                boot = paired_bootstrap_delta(
                    probs_tg, it["probs_raw"], it["labels"], n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
                )
                rows.append({
                    "model": args.model,
                    "seed": args.seed,
                    "category": it["category"],
                    "corruption": it["corruption"],
                    "severity": it["severity"],
                    "method": tag,
                    **met,
                    **it["shift_info"],
                    "t_applied": t_eff,
                    "gate_alpha": alpha_val,
                    **boot,
                })

            for m_tag, sig_key in v3_signals:
                u_val = it["shift_info"][sig_key]
                t_eff = v3_gates[m_tag].effective_temperature(u_val, ts_cal.temperature)
                probs_v3 = softmax_np(it["logits"], temperature=t_eff)
                met = evaluate_all_metrics(probs_v3, it["labels"], n_bins=n_bins)
                boot = paired_bootstrap_delta(
                    probs_v3, it["probs_raw"], it["labels"], n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
                )
                rows.append({
                    "model": args.model,
                    "seed": args.seed,
                    "category": it["category"],
                    "corruption": it["corruption"],
                    "severity": it["severity"],
                    "method": m_tag,
                    **met,
                    **it["shift_info"],
                    "t_applied": t_eff,
                    "gate_alpha": float(t_eff / ts_cal.temperature),
                    **boot,
                })

    s_all = np.array([it["shift_info"]["shift_score_S"] for it in subset_cache_mem.values()], dtype=np.float64)
    y_all = np.array([it["ts_inversion_label"] for it in subset_cache_mem.values()], dtype=np.int32)
    t_orc_all = np.array([it["t_oracle"] for it in subset_cache_mem.values()], dtype=np.float64)
    full_gate = InversionGate().fit(s_all, y_all)
    for tag, base_t in [("tg_sac_loco", ts_cal.temperature), ("tg_sac_dual_loco", t_id_dual)]:
        t_eff, alpha_val = full_gate.effective_temperature(clean_info["shift_info"]["shift_score_S"], base_t)
        probs_tg = softmax_np(test_logits, temperature=t_eff)
        met = evaluate_all_metrics(probs_tg, test_labels, n_bins=n_bins)
        boot = paired_bootstrap_delta(
            probs_tg, clean_info["probs_raw"], test_labels, n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
        )
        rows.append({
            "model": args.model,
            "seed": args.seed,
            "category": "clean",
            "corruption": "clean",
            "severity": 0,
            "method": tag,
            **met,
            **clean_info["shift_info"],
            "t_applied": t_eff,
            "gate_alpha": alpha_val,
            **boot,
        })

    for m_tag, sig_key in v3_signals:
        u_all = np.array([it["shift_info"][sig_key] for it in subset_cache_mem.values()], dtype=np.float64)
        full_v3 = ShiftAdaptiveTemperatureGate().fit(u_all, t_orc_all, ts_cal.temperature)
        t_eff = full_v3.effective_temperature(clean_info["shift_info"][sig_key], ts_cal.temperature)
        probs_v3 = softmax_np(test_logits, temperature=t_eff)
        met = evaluate_all_metrics(probs_v3, test_labels, n_bins=n_bins)
        boot = paired_bootstrap_delta(
            probs_v3, clean_info["probs_raw"], test_labels, n_boot=n_boot, n_bins=n_bins, ci_level=ci_level, seed=boot_seed
        )
        rows.append({
            "model": args.model,
            "seed": args.seed,
            "category": "clean",
            "corruption": "clean",
            "severity": 0,
            "method": m_tag,
            **met,
            **clean_info["shift_info"],
            "t_applied": t_eff,
            "gate_alpha": float(t_eff / ts_cal.temperature),
            **boot,
        })

    df = pd.DataFrame(rows)
    csv_path = tables_dir / f"{run_id}_metrics.csv"
    df.to_csv(csv_path, index=False)

    df_ts_shift = df[(df["method"] == "ts") & (df["severity"] > 0)]
    correlations = {}
    for col in ["shift_score_S", "mmd_norm", "d_z", "fallback_centroid_dist", "fallback_msp_drift", "fallback_ent_drift"]:
        correlations[col] = cluster_bootstrap_spearman(
            df_ts_shift[col].values,
            df_ts_shift["delta_ece"].values,
            df_ts_shift["corruption"].values,
            n_boot=2000,
            ci_level=ci_level,
            seed=boot_seed,
        )

    df_orc_shift = df[(df["method"] == "oracle_ts") & (df["severity"] > 0)]
    max_orc_row = df_orc_shift.sort_values("t_applied", ascending=False).iloc[0]
    oracle_max_info = {
        "max_t_oracle": round(float(max_orc_row["t_applied"]), 4),
        "corruption": str(max_orc_row["corruption"]),
        "severity": int(max_orc_row["severity"]),
        "source_csv": f"results/tables/{run_id}_metrics.csv",
    }

    summary_by_sev = (
        df.groupby(["method", "severity"])[["accuracy", "ece", "brier", "nll", "miscls_auroc", "delta_ece", "delta_brier", "delta_nll"]]
        .mean()
        .reset_index()
    )
    summary_by_sev.to_csv(tables_dir / f"{run_id}_summary_by_severity.csv", index=False)

    inv_summary = (
        df[df["severity"] > 0]
        .groupby("method")
        .agg(
            total_subsets=("delta_ece", "count"),
            mean_ece=("ece", "mean"),
            mean_brier=("brier", "mean"),
            mean_nll=("nll", "mean"),
            mean_auroc=("miscls_auroc", "mean"),
            mean_delta_ece=("delta_ece", "mean"),
            max_delta_ece=("delta_ece", "max"),
            confirmed_ece_inversions=("inversion_ece_confirmed", "sum"),
            confirmed_brier_inversions=("inversion_brier_confirmed", "sum"),
            confirmed_nll_inversions=("inversion_nll_confirmed", "sum"),
        )
        .reset_index()
    )
    inv_summary.to_csv(tables_dir / f"{run_id}_inversion_summary.csv", index=False)

    meta_summary = {
        "run_id": run_id,
        "n_boot": n_boot,
        "ts_temperature_5k": ts_cal.temperature,
        "ets_temperature_5k": ets_cal.temperature,
        "ets_weights": list(ets_cal.weights),
        "isotonic_nll_diagnostic": {
            "fit_split": "cal_5k (N=5000)",
            "smooth_eps": iso_smooth_eps,
            "mean_true_prob_below_1e_6": round(float(np.mean(iso_zero_fracs)), 6) if iso_zero_fracs else 0.0,
            "unsmoothed_worse_than_ts_nll_ci95": int(iso_worse_ts_ci),
            "smoothed_worse_than_ts_nll_ci95": int(iso_smooth_worse_ts_ci),
            "total_shifted_subsets": len(cached_subsets),
        },
        "oracle_max_temperature": oracle_max_info,
        "dual_reg_ablation": dual_reg,
        "loco_gate_params": loco_gate_params,
        "loco_v3_params": loco_v3_params,
        "spearman_correlations_with_ts_delta_ece": correlations,
    }
    with open(tables_dir / f"{run_id}_summary.json", "w", encoding="utf-8") as f:
        json.dump(meta_summary, f, indent=2)

    print(f"\n[5/5] Saved tables -> {csv_path}")
    print("\n=== SUMMARY ACROSS CORRUPTED SUBSETS (Severities 1–5) ===")
    print(inv_summary.to_string(index=False))
    print("\n=== SPEARMAN CORRELATION WITH TS ΔECE (15-Corruption Cluster Bootstrap 95% CI) ===")
    for k, v in correlations.items():
        print(f"  {k:24s}: rho = {v['spearman_rho']:+.4f}  [95% CI: {v['cluster_ci_low']:+.4f}, {v['cluster_ci_high']:+.4f}]")


if __name__ == "__main__":
    main()
