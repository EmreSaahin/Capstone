from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.tg_sac import ShiftAdaptiveTemperatureGate
from src.evaluation.metrics import compute_brier, compute_ece, compute_nll, softmax_np
from src.utils.repro import get_all_corruptions, get_corruption_to_category, load_config


MODELS = [
    ("resnet50", "ResNet-50 (CNN)"),
    ("wrn28_10", "WideResNet-28-10 (Wide CNN)"),
    ("vit_small", "ViT-Small/16 (Transformer)"),
]
SEEDS = [42, 43, 44]
WINDOWS = [32, 64, 128, 256, 512, 10000]
SIGNALS = [
    ("ent", "tg_sac_v3_ent_loco"),
    ("msp", "tg_sac_v3_msp_loco"),
]
EMA_GAMMA = 0.2


def compute_id_logit_ref_stats(clean_logits: np.ndarray, ref_batch_size: int = 64, seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(clean_logits)
    perm = rng.permutation(n)
    batch_pool_idx = perm[n // 2 :]
    n_batches = len(batch_pool_idx) // ref_batch_size

    msp_vals: List[float] = []
    ent_vals: List[float] = []
    for i in range(n_batches):
        b_idx = batch_pool_idx[i * ref_batch_size : (i + 1) * ref_batch_size]
        probs = softmax_np(clean_logits[b_idx].astype(np.float64), 1.0)
        msp_vals.append(float(np.mean(np.max(probs, axis=1))))
        ent_vals.append(float(np.mean(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))))

    return {
        "mu_msp": float(np.mean(msp_vals)),
        "sigma_msp": float(np.std(msp_vals, ddof=1) + 1e-8),
        "mu_ent": float(np.mean(ent_vals)),
        "sigma_ent": float(np.std(ent_vals, ddof=1) + 1e-8),
    }


def eval_streaming_subset(
    logits: np.ndarray,
    sample_stats: np.ndarray,
    mu_id: float,
    sigma_id: float,
    gate: ShiftAdaptiveTemperatureGate,
    t_id: float,
    window: int,
    mode: str,
) -> Tuple[np.ndarray, float]:
    n = len(logits)
    if window >= n:
        u = abs(float(np.mean(sample_stats)) - mu_id) / sigma_id
        t_eff = gate.effective_temperature(u, t_id)
        return softmax_np(logits, temperature=t_eff), 0.0

    probs_out = np.empty_like(logits, dtype=np.float64)
    temps: List[float] = []
    running = float(mu_id)

    for start in range(0, n, window):
        end = min(start + window, n)
        batch_mean = float(np.mean(sample_stats[start:end]))
        if mode == "ema":
            running = (1.0 - EMA_GAMMA) * running + EMA_GAMMA * batch_mean
            stat_val = running
        else:
            stat_val = batch_mean
        u = abs(stat_val - mu_id) / sigma_id
        t_eff = gate.effective_temperature(u, t_id)
        temps.append(t_eff)
        probs_out[start:end] = softmax_np(logits[start:end], temperature=t_eff)

    return probs_out, float(np.std(temps)) if len(temps) > 1 else 0.0


def main() -> None:
    cfg = load_config()
    n_bins = int(cfg["evaluation"]["ece_bins"])
    ref_bs = int(cfg["tg_sac"]["ref_batch_size"])
    all_corrs = get_all_corruptions(cfg)
    corr_to_cat = get_corruption_to_category(cfg)
    severities = cfg["corruptions"]["severities"]

    cache_root = ROOT / cfg["paths"]["cache_dir"]
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"

    per_seed_rows: List[Dict[str, Any]] = []

    for model_key, arch_label in MODELS:
        for seed in SEEDS:
            run_id = f"{model_key}_seed{seed}"
            cdir = cache_root / run_id

            cal = np.load(cdir / "cal_5k.npz")
            ref_stats = compute_id_logit_ref_stats(cal["logits"], ref_batch_size=ref_bs, seed=42)

            with open(tables_dir / f"{run_id}_summary.json", "r", encoding="utf-8") as f:
                summ = json.load(f)
            t_id = float(summ["ts_temperature_5k"])
            loco_params = summ["loco_v3_params"]

            gates: Dict[Tuple[str, str], ShiftAdaptiveTemperatureGate] = {}
            for cat, pdict in loco_params.items():
                for sig_short, method_tag in SIGNALS:
                    p = pdict[method_tag]
                    gates[(cat, sig_short)] = ShiftAdaptiveTemperatureGate(w=float(p["w"]), kappa=float(p["kappa"]))

            modes_windows: List[Tuple[str, int]] = []
            for w in WINDOWS:
                if w == 10000:
                    modes_windows.append(("batch", w))
                else:
                    modes_windows.append(("window", w))
                    modes_windows.append(("ema", w))

            accum: Dict[Tuple[str, str, int], List[Dict[str, float]]] = {
                (sig_short, mode, w): [] for sig_short, _ in SIGNALS for mode, w in modes_windows
            }

            for c_idx, c_name in enumerate(all_corrs):
                cat = corr_to_cat[c_name]
                for sev in severities:
                    d = np.load(cdir / "cifar10c" / f"{c_name}_s{sev}.npz")
                    lg = d["logits"].astype(np.float64)
                    lb = d["labels"].astype(np.int64)

                    rng = np.random.default_rng(42 + c_idx * 10 + sev)
                    perm = rng.permutation(len(lb))
                    lg = lg[perm]
                    lb = lb[perm]

                    p_raw = softmax_np(lg, 1.0)
                    sample_msp = np.max(p_raw, axis=1)
                    sample_ent = -np.sum(p_raw * np.log(np.clip(p_raw, 1e-12, 1.0)), axis=1)
                    raw_ece = compute_ece(p_raw, lb, n_bins=n_bins)

                    stat_lookup = {
                        "ent": (sample_ent, ref_stats["mu_ent"], ref_stats["sigma_ent"]),
                        "msp": (sample_msp, ref_stats["mu_msp"], ref_stats["sigma_msp"]),
                    }

                    for sig_short, _ in SIGNALS:
                        s_arr, mu_id, sigma_id = stat_lookup[sig_short]
                        gate = gates[(cat, sig_short)]
                        for mode, w in modes_windows:
                            p_cal, t_std = eval_streaming_subset(lg, s_arr, mu_id, sigma_id, gate, t_id, w, mode)
                            ece = compute_ece(p_cal, lb, n_bins=n_bins)
                            brier = compute_brier(p_cal, lb)
                            nll = compute_nll(p_cal, lb)
                            accum[(sig_short, mode, w)].append({
                                "severity": float(sev),
                                "ece": ece,
                                "brier": brier,
                                "nll": nll,
                                "t_std": t_std,
                                "worse_raw": float(ece > raw_ece),
                            })

            for (sig_short, mode, w), recs in accum.items():
                df_r = pd.DataFrame(recs)
                s5 = df_r[df_r["severity"] == 5]
                per_seed_rows.append({
                    "model": model_key,
                    "architecture": arch_label,
                    "seed": seed,
                    "signal": sig_short,
                    "mode": mode,
                    "window": w,
                    "shift_ece": float(df_r["ece"].mean()),
                    "s5_ece": float(s5["ece"].mean()),
                    "shift_brier": float(df_r["brier"].mean()),
                    "shift_nll": float(df_r["nll"].mean()),
                    "s5_nll": float(s5["nll"].mean()),
                    "temp_jitter_std": float(df_r["t_std"].mean()),
                    "worse_raw_count": int(df_r["worse_raw"].sum()),
                })

            print(f"  [OK] {run_id:16s} | completed streaming window & EMA sweep across 75 subsets", flush=True)

    ps_df = pd.DataFrame(per_seed_rows)
    ps_df.to_csv(tables_dir / "week4_step3_streaming_metrics.csv", index=False)

    agg_rows: List[Dict[str, Any]] = []
    for model_key, arch_label in MODELS:
        for sig_short, _ in SIGNALS:
            base = ps_df[
                (ps_df["model"] == model_key)
                & (ps_df["signal"] == sig_short)
                & (ps_df["mode"] == "batch")
            ]
            base_ece = float(base["shift_ece"].mean())
            base_nll = float(base["shift_nll"].mean())

            for mode in ["window", "ema", "batch"]:
                w_list = [10000] if mode == "batch" else [w for w in WINDOWS if w < 10000]
                for w in w_list:
                    sub = ps_df[
                        (ps_df["model"] == model_key)
                        & (ps_df["signal"] == sig_short)
                        & (ps_df["mode"] == mode)
                        & (ps_df["window"] == w)
                    ]
                    rec: Dict[str, Any] = {
                        "model": model_key,
                        "architecture": arch_label,
                        "signal": sig_short,
                        "mode": mode,
                        "window": w,
                        "n_seeds": len(SEEDS),
                    }
                    for col in ["shift_ece", "s5_ece", "shift_brier", "shift_nll", "s5_nll", "temp_jitter_std"]:
                        rec[f"{col}_mean"] = round(float(sub[col].mean()), 5)
                        rec[f"{col}_std"] = round(float(sub[col].std(ddof=1)), 5)
                    rec["delta_ece_vs_batch"] = round(float(sub["shift_ece"].mean()) - base_ece, 5)
                    rec["delta_nll_vs_batch"] = round(float(sub["shift_nll"].mean()) - base_nll, 5)
                    rec["total_worse_raw_225"] = int(sub["worse_raw_count"].sum())
                    agg_rows.append(rec)

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(tables_dir / "week4_step3_streaming_summary.csv", index=False)

    print("\n=== WEEK 4 STEP 3: STREAMING WINDOW & EMA ABLATION (ENTROPY DRIFT, 3-SEED MEAN) ===")
    ent_view = agg_df[agg_df["signal"] == "ent"]
    print(
        ent_view[
            [
                "model",
                "mode",
                "window",
                "shift_ece_mean",
                "delta_ece_vs_batch",
                "shift_nll_mean",
                "delta_nll_vs_batch",
                "temp_jitter_std_mean",
                "total_worse_raw_225",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
