from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.methods import TemperatureScaler
from src.calibration.tg_sac import InversionGate, ShiftAdaptiveTemperatureGate
from src.evaluation.metrics import compute_brier, compute_ece, compute_nll, softmax_np
from src.utils.repro import load_config


MODELS = [
    ("resnet50", "ResNet-50 (CNN)", "shift_score_S"),
    ("wrn28_10", "WideResNet-28-10 (Wide CNN)", "shift_score_S"),
    ("vit_small", "ViT-Small/16 (Transformer)", "fallback_ent_drift"),
]
SEEDS = [42, 43, 44]
UNDERCONF_SCALE = 3.0
CONTRACTION_BETA = 0.5


def build_boot_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n), dtype=np.int32)


def precompute_boot_ece_raw(
    p_raw: np.ndarray,
    labels: np.ndarray,
    boot_idx: np.ndarray,
    n_bins: int = 15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n, k = p_raw.shape
    edges = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    conf_r = np.max(p_raw, axis=1)
    acc_r = (np.argmax(p_raw, axis=1) == labels).astype(np.float64)
    bin_r = np.clip(np.digitize(conf_r, edges, right=True), 0, n_bins - 1)
    diff_r = acc_r - conf_r

    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), labels] = 1.0
    brier_r_i = np.sum((p_raw - one_hot) ** 2, axis=1)
    nll_r_i = -np.log(np.clip(p_raw[np.arange(n), labels], 1e-12, 1.0))

    ece_r = float(np.sum(np.abs(np.bincount(bin_r, weights=diff_r, minlength=n_bins))) / n)
    n_boot = boot_idx.shape[0]
    boot_ece_r = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = boot_idx[b]
        boot_ece_r[b] = float(np.sum(np.abs(np.bincount(bin_r[idx], weights=diff_r[idx], minlength=n_bins))) / n)

    return boot_ece_r, brier_r_i, nll_r_i, ece_r


def fast_paired_bootstrap_with_raw(
    p_cal: np.ndarray,
    labels: np.ndarray,
    boot_idx: np.ndarray,
    boot_ece_r: np.ndarray,
    brier_r_i: np.ndarray,
    nll_r_i: np.ndarray,
    ece_r: float,
    n_bins: int = 15,
    ci_level: float = 0.95,
) -> Dict[str, Any]:
    n, k = p_cal.shape
    edges = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    conf_c = np.max(p_cal, axis=1)
    acc_c = (np.argmax(p_cal, axis=1) == labels).astype(np.float64)
    bin_c = np.clip(np.digitize(conf_c, edges, right=True), 0, n_bins - 1)
    diff_c = acc_c - conf_c

    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), labels] = 1.0
    brier_diff_i = np.sum((p_cal - one_hot) ** 2, axis=1) - brier_r_i
    nll_diff_i = -np.log(np.clip(p_cal[np.arange(n), labels], 1e-12, 1.0)) - nll_r_i

    ece_c = float(np.sum(np.abs(np.bincount(bin_c, weights=diff_c, minlength=n_bins))) / n)
    d_ece = ece_c - ece_r
    d_brier = float(np.mean(brier_diff_i))
    d_nll = float(np.mean(nll_diff_i))

    n_boot = boot_idx.shape[0]
    boot_ece_c = np.empty(n_boot, dtype=np.float64)
    boot_brier = np.empty(n_boot, dtype=np.float64)
    boot_nll = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = boot_idx[b]
        boot_ece_c[b] = float(np.sum(np.abs(np.bincount(bin_c[idx], weights=diff_c[idx], minlength=n_bins))) / n)
        boot_brier[b] = float(np.mean(brier_diff_i[idx]))
        boot_nll[b] = float(np.mean(nll_diff_i[idx]))

    boot_ece = boot_ece_c - boot_ece_r
    alpha = 1.0 - ci_level
    e_lo, e_hi = np.quantile(boot_ece, [alpha / 2.0, 1.0 - alpha / 2.0])
    b_lo, b_hi = np.quantile(boot_brier, [alpha / 2.0, 1.0 - alpha / 2.0])
    n_lo, n_hi = np.quantile(boot_nll, [alpha / 2.0, 1.0 - alpha / 2.0])

    return {
        "delta_ece": d_ece,
        "delta_ece_ci_low": float(e_lo),
        "delta_ece_ci_high": float(e_hi),
        "inversion_ece_confirmed": bool(e_lo > 0.0),
        "delta_brier": d_brier,
        "delta_brier_ci_low": float(b_lo),
        "delta_brier_ci_high": float(b_hi),
        "inversion_brier_confirmed": bool(b_lo > 0.0),
        "delta_nll": d_nll,
        "delta_nll_ci_low": float(n_lo),
        "delta_nll_ci_high": float(n_hi),
        "inversion_nll_confirmed": bool(n_lo > 0.0),
    }


def transform_logits(logits: np.ndarray, regime: str, severity: int) -> np.ndarray:
    if regime == "underconfident_tid_lt_1":
        return logits / UNDERCONF_SCALE
    if regime == "logit_contraction_w_neg":
        return logits / (1.0 + CONTRACTION_BETA * float(severity))
    raise ValueError(f"Unknown regime: {regime}")


def plot_stress_test(agg_df: pd.DataFrame, figs_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 8.8))
    regimes = [
        ("underconfident_tid_lt_1", "Regime A: Underconfident Backbone ($T_{ID} < 1$, Hekler-2025)"),
        ("logit_contraction_w_neg", "Regime B: Shift Logit-Contraction ($T_{oracle} < T_{ID} \\Rightarrow w < 0$)"),
    ]
    bar_specs = [
        ("raw", "Raw", "#555555"),
        ("ts", "Static\nTS", "#D62728"),
        ("tg_sac_v2_loco", "TG-SAC\nv2 Gate", "#FF7F0E"),
        ("tg_sac_v3_loco", "TG-SAC\nv3 (Ours)", "#1F77B4"),
        ("oracle_ts", "Oracle\nTS", "#2CA02C"),
    ]
    x = np.arange(len(bar_specs))
    colors = [c for _, _, c in bar_specs]

    for row_idx, (reg_key, reg_title) in enumerate(regimes):
        for col_idx, (model_key, arch_label, _) in enumerate(MODELS):
            ax = axes[row_idx, col_idx]
            sub = agg_df[(agg_df["regime"] == reg_key) & (agg_df["model"] == model_key)].set_index("method")
            means = [float(sub.loc[m, "shift_ece_mean"]) for m, _, _ in bar_specs]
            stds = [float(sub.loc[m, "shift_ece_std"]) for m, _, _ in bar_specs]
            invs = [int(sub.loc[m, "total_ece_inv_225"]) for m, _, _ in bar_specs]

            bars = ax.bar(x, means, yerr=stds, capsize=3.8, color=colors, alpha=0.92, edgecolor="black", linewidth=0.6)
            ymax = max(m + s for m, s in zip(means, stds))
            ax.set_ylim(0, ymax * 1.40)

            for bar, mv, sv, iv in zip(bars, means, stds, invs):
                txt = f"{mv:.3f}\n({iv} inv)" if iv > 0 else f"{mv:.3f}\n(0 inv)"
                txt_col = "#B00020" if iv > 0 else "#111111"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    mv + sv + ymax * 0.03,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color=txt_col,
                )

            t_id_m = float(sub.loc["ts", "t_id_mean"])
            w_m = float(sub.loc["tg_sac_v3_loco", "learned_w_mean"])
            w_s = float(sub.loc["tg_sac_v3_loco", "learned_w_std"])
            ax.text(
                0.97,
                0.95,
                f"$T_{{ID}}$ = {t_id_m:.2f}\nLearned $w$ = {w_m:+.2f} ± {w_s:.2f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.2,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.32", facecolor="#F0F6FC", edgecolor="#88AAC8", alpha=0.95),
            )

            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl, _ in bar_specs], fontsize=8.6)
            if col_idx == 0:
                ax.set_ylabel("Mean Shifted ECE (↓)", fontweight="bold", fontsize=10.5)
            if row_idx == 0:
                ax.set_title(arch_label, fontweight="bold", fontsize=12.5)
            if col_idx == 1:
                ax.set_xlabel(reg_title, fontweight="bold", fontsize=9.8, labelpad=6)
            ax.grid(True, axis="y", alpha=0.35)

    fig.suptitle(
        "Bidirectional TG-SAC v3 Stress Test Across 9 Models (Strict LOCO-CV, B=1,000 Bootstrap): Both $w > 0$ and $w < 0$ Inversion Regimes",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(figs_dir / "week5_bidirectional_stress_test.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    n_bins = int(cfg["evaluation"]["ece_bins"])
    n_boot = int(cfg["evaluation"]["bootstrap_samples"])
    boot_seed = int(cfg["evaluation"]["bootstrap_seed"])
    ci_level = float(cfg["evaluation"]["ci_level"])

    cache_root = ROOT / cfg["paths"]["cache_dir"]
    tables_dir = ROOT / cfg["paths"]["results_dir"] / "tables"
    figs_dir = ROOT / cfg["paths"]["results_dir"] / "figures"

    boot_idx_10k = build_boot_indices(10000, n_boot=n_boot, seed=boot_seed)
    regimes = ["underconfident_tid_lt_1", "logit_contraction_w_neg"]
    per_seed_rows: List[Dict[str, Any]] = []
    fold_param_rows: List[Dict[str, Any]] = []

    for model_key, arch_label, sig_col in MODELS:
        for seed in SEEDS:
            run_id = f"{model_key}_seed{seed}"
            cdir = cache_root / run_id
            cal = np.load(cdir / "cal_5k.npz")
            cal_lg_orig = cal["logits"].astype(np.float64)
            cal_lb = cal["labels"].astype(np.int64)

            clean = np.load(cdir / "clean_test.npz")
            clean_lg_orig = clean["logits"].astype(np.float64)
            clean_lb = clean["labels"].astype(np.int64)

            mdf = pd.read_csv(tables_dir / f"{run_id}_metrics.csv")
            orc_df = mdf[mdf["method"] == "oracle_ts"].copy()
            clean_sig = float(orc_df[orc_df["severity"] == 0][sig_col].iloc[0])
            shift_meta = orc_df[orc_df["severity"] > 0].copy()
            present_cats = sorted(shift_meta["category"].unique().tolist())

            cached_subsets: List[Dict[str, Any]] = []
            for _, srow in shift_meta.iterrows():
                c_name = str(srow["corruption"])
                sev = int(srow["severity"])
                d = np.load(cdir / "cifar10c" / f"{c_name}_s{sev}.npz")
                cached_subsets.append({
                    "corruption": c_name,
                    "severity": sev,
                    "category": str(srow["category"]),
                    "sig": float(srow[sig_col]),
                    "logits": d["logits"].astype(np.float64),
                    "labels": d["labels"].astype(np.int64),
                    "t_oracle_orig": float(srow["t_applied"]),
                })

            for regime in regimes:
                cal_lg = transform_logits(cal_lg_orig, regime, severity=0)
                clean_lg = transform_logits(clean_lg_orig, regime, severity=0)
                ts_cal = TemperatureScaler(beta=0.0).fit(cal_lg, cal_lb)
                t_id = float(ts_cal.temperature)

                scale_fn = (
                    (lambda sev: UNDERCONF_SCALE)
                    if regime == "underconfident_tid_lt_1"
                    else (lambda sev: 1.0 + CONTRACTION_BETA * float(sev))
                )

                subset_items: List[Dict[str, Any]] = []
                for it in cached_subsets:
                    lg = transform_logits(it["logits"], regime, severity=it["severity"])
                    lb = it["labels"]
                    t_orc = float(np.clip(it["t_oracle_orig"] / scale_fn(it["severity"]), 0.2, 10.0))
                    p_raw = softmax_np(lg, 1.0)
                    p_ts = softmax_np(lg, t_id)
                    p_orc = softmax_np(lg, t_orc)

                    boot_ece_r, brier_r_i, nll_r_i, ece_r = precompute_boot_ece_raw(
                        p_raw, lb, boot_idx_10k, n_bins=n_bins
                    )
                    ts_boot = fast_paired_bootstrap_with_raw(
                        p_ts, lb, boot_idx_10k, boot_ece_r, brier_r_i, nll_r_i, ece_r, n_bins=n_bins, ci_level=ci_level
                    )
                    orc_boot = fast_paired_bootstrap_with_raw(
                        p_orc, lb, boot_idx_10k, boot_ece_r, brier_r_i, nll_r_i, ece_r, n_bins=n_bins, ci_level=ci_level
                    )

                    subset_items.append({
                        **it,
                        "logits_t": lg,
                        "p_raw": p_raw,
                        "p_ts": p_ts,
                        "p_orc": p_orc,
                        "t_oracle": t_orc,
                        "boot_ece_r": boot_ece_r,
                        "brier_r_i": brier_r_i,
                        "nll_r_i": nll_r_i,
                        "ece_r": ece_r,
                        "ts_inv_label": int(ts_boot["delta_ece"] > 0.0),
                        "ts_boot": ts_boot,
                        "orc_boot": orc_boot,
                    })

                v2_evals: Dict[Tuple[str, int], Tuple[np.ndarray, Dict[str, Any], float]] = {}
                v3_evals: Dict[Tuple[str, int], Tuple[np.ndarray, Dict[str, Any], float]] = {}
                fold_ws: List[float] = []

                for held_out_cat in present_cats:
                    tr = [it for it in subset_items if it["category"] != held_out_cat]
                    te = [it for it in subset_items if it["category"] == held_out_cat]

                    u_tr = np.array([it["sig"] for it in tr], dtype=np.float64)
                    y_inv_tr = np.array([it["ts_inv_label"] for it in tr], dtype=np.int32)
                    t_orc_tr = np.array([it["t_oracle"] for it in tr], dtype=np.float64)

                    gate_v2 = InversionGate().fit(u_tr, y_inv_tr)
                    gate_v3 = ShiftAdaptiveTemperatureGate(t_min=0.2, t_max=10.0).fit(u_tr, t_orc_tr, t_id)
                    fold_ws.append(float(gate_v3.w))
                    fold_param_rows.append({
                        "regime": regime,
                        "model": model_key,
                        "seed": seed,
                        "held_out_cat": held_out_cat,
                        "t_id": t_id,
                        "v2_tau_inv": gate_v2.tau_inv,
                        "v3_w": gate_v3.w,
                        "v3_kappa": gate_v3.kappa,
                    })

                    for it in te:
                        key = (it["corruption"], it["severity"])
                        t_v2, _ = gate_v2.effective_temperature(it["sig"], t_id)
                        p_v2 = softmax_np(it["logits_t"], t_v2)
                        b_v2 = fast_paired_bootstrap_with_raw(
                            p_v2,
                            it["labels"],
                            boot_idx_10k,
                            it["boot_ece_r"],
                            it["brier_r_i"],
                            it["nll_r_i"],
                            it["ece_r"],
                            n_bins=n_bins,
                            ci_level=ci_level,
                        )
                        v2_evals[key] = (p_v2, b_v2, t_v2)

                        t_v3 = gate_v3.effective_temperature(it["sig"], t_id)
                        p_v3 = softmax_np(it["logits_t"], t_v3)
                        b_v3 = fast_paired_bootstrap_with_raw(
                            p_v3,
                            it["labels"],
                            boot_idx_10k,
                            it["boot_ece_r"],
                            it["brier_r_i"],
                            it["nll_r_i"],
                            it["ece_r"],
                            n_bins=n_bins,
                            ci_level=ci_level,
                        )
                        v3_evals[key] = (p_v3, b_v3, t_v3)

                u_all = np.array([it["sig"] for it in subset_items], dtype=np.float64)
                y_inv_all = np.array([it["ts_inv_label"] for it in subset_items], dtype=np.int32)
                t_orc_all = np.array([it["t_oracle"] for it in subset_items], dtype=np.float64)
                full_v2 = InversionGate().fit(u_all, y_inv_all)
                full_v3 = ShiftAdaptiveTemperatureGate(t_min=0.2, t_max=10.0).fit(u_all, t_orc_all, t_id)

                t_v2_cl, _ = full_v2.effective_temperature(clean_sig, t_id)
                t_v3_cl = full_v3.effective_temperature(clean_sig, t_id)
                t_orc_cl = float(TemperatureScaler(beta=0.0).fit(clean_lg, clean_lb).temperature)

                clean_probs = {
                    "raw": softmax_np(clean_lg, 1.0),
                    "ts": softmax_np(clean_lg, t_id),
                    "tg_sac_v2_loco": softmax_np(clean_lg, t_v2_cl),
                    "tg_sac_v3_loco": softmax_np(clean_lg, t_v3_cl),
                    "oracle_ts": softmax_np(clean_lg, t_orc_cl),
                }

                for m_name in ["raw", "ts", "tg_sac_v2_loco", "tg_sac_v3_loco", "oracle_ts"]:
                    eces, briers, nlls = [], [], []
                    ece_invs, brier_invs, nll_invs = 0, 0, 0
                    t_applied_list = []

                    for it in subset_items:
                        key = (it["corruption"], it["severity"])
                        lb = it["labels"]
                        if m_name == "raw":
                            p, boot, ta = it["p_raw"], None, 1.0
                        elif m_name == "ts":
                            p, boot, ta = it["p_ts"], it["ts_boot"], t_id
                        elif m_name == "tg_sac_v2_loco":
                            p, boot, ta = v2_evals[key]
                        elif m_name == "tg_sac_v3_loco":
                            p, boot, ta = v3_evals[key]
                        else:
                            p, boot, ta = it["p_orc"], it["orc_boot"], it["t_oracle"]

                        eces.append(compute_ece(p, lb, n_bins=n_bins))
                        briers.append(compute_brier(p, lb))
                        nlls.append(compute_nll(p, lb))
                        t_applied_list.append(float(ta))
                        if boot is not None:
                            ece_invs += int(boot["inversion_ece_confirmed"])
                            brier_invs += int(boot["inversion_brier_confirmed"])
                            nll_invs += int(boot["inversion_nll_confirmed"])

                    per_seed_rows.append({
                        "regime": regime,
                        "model": model_key,
                        "architecture": arch_label,
                        "seed": seed,
                        "method": m_name,
                        "t_id": t_id,
                        "t_shift_mean": float(np.mean(t_applied_list)),
                        "learned_w": float(np.mean(fold_ws)) if m_name == "tg_sac_v3_loco" else float("nan"),
                        "clean_ece": compute_ece(clean_probs[m_name], clean_lb, n_bins=n_bins),
                        "shift_ece": float(np.mean(eces)),
                        "shift_brier": float(np.mean(briers)),
                        "shift_nll": float(np.mean(nlls)),
                        "confirmed_ece_inv": ece_invs,
                        "confirmed_brier_inv": brier_invs,
                        "confirmed_nll_inv": nll_invs,
                    })

            print(f"  [OK] {run_id:16s} | completed both stress-test regimes (B={n_boot})", flush=True)

    ps_df = pd.DataFrame(per_seed_rows)
    ps_df.to_csv(tables_dir / "week5_step1_stress_metrics.csv", index=False)
    pd.DataFrame(fold_param_rows).to_csv(tables_dir / "week5_step1_stress_loco_params.csv", index=False)

    agg_rows: List[Dict[str, Any]] = []
    for regime in regimes:
        for model_key, arch_label, _ in MODELS:
            for m_name in ["raw", "ts", "tg_sac_v2_loco", "tg_sac_v3_loco", "oracle_ts"]:
                sub = ps_df[(ps_df["regime"] == regime) & (ps_df["model"] == model_key) & (ps_df["method"] == m_name)]
                rec: Dict[str, Any] = {
                    "regime": regime,
                    "model": model_key,
                    "architecture": arch_label,
                    "method": m_name,
                    "n_seeds": len(SEEDS),
                }
                for col in ["t_id", "t_shift_mean", "clean_ece", "shift_ece", "shift_brier", "shift_nll"]:
                    rec[f"{col}_mean"] = round(float(sub[col].mean()), 5)
                    rec[f"{col}_std"] = round(float(sub[col].std(ddof=1)), 5)
                if m_name == "tg_sac_v3_loco":
                    rec["learned_w_mean"] = round(float(sub["learned_w"].mean()), 4)
                    rec["learned_w_std"] = round(float(sub["learned_w"].std(ddof=1)), 4)
                else:
                    rec["learned_w_mean"] = float("nan")
                    rec["learned_w_std"] = float("nan")
                rec["total_ece_inv_225"] = int(sub["confirmed_ece_inv"].sum())
                rec["total_brier_inv_225"] = int(sub["confirmed_brier_inv"].sum())
                rec["total_nll_inv_225"] = int(sub["confirmed_nll_inv"].sum())
                agg_rows.append(rec)

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(tables_dir / "week5_step1_stress_summary.csv", index=False)
    plot_stress_test(agg_df, figs_dir)

    print("\n=== WEEK 5 STEP 1: BIDIRECTIONAL INVERSION STRESS TEST (3-SEED MEAN, B=1000) ===")
    print(
        agg_df[
            [
                "regime",
                "model",
                "method",
                "t_id_mean",
                "t_shift_mean_mean",
                "learned_w_mean",
                "clean_ece_mean",
                "shift_ece_mean",
                "shift_nll_mean",
                "total_ece_inv_225",
                "total_nll_inv_225",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
