from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from src.calibration.methods import TemperatureScaler
from src.evaluation.metrics import compute_brier, compute_ece, compute_nll, softmax_np


def _rbf_mmd2(x: np.ndarray, y: np.ndarray, sigmas: np.ndarray) -> float:
    d_xx = cdist(x, x, metric="sqeuclidean")
    d_yy = cdist(y, y, metric="sqeuclidean")
    d_xy = cdist(x, y, metric="sqeuclidean")

    n = x.shape[0]
    m = y.shape[0]
    mmd2 = 0.0
    for s in sigmas:
        gamma = 1.0 / (2.0 * (s ** 2) + 1e-12)
        k_xx = np.exp(-gamma * d_xx)
        k_yy = np.exp(-gamma * d_yy)
        k_xy = np.exp(-gamma * d_xy)
        sum_xx = (np.sum(k_xx) - np.trace(k_xx)) / max(n * (n - 1), 1)
        sum_yy = (np.sum(k_yy) - np.trace(k_yy)) / max(m * (m - 1), 1)
        sum_xy = np.mean(k_xy)
        mmd2 += float(sum_xx + sum_yy - 2.0 * sum_xy)

    return float(max(mmd2 / len(sigmas), 0.0))


@dataclass
class ShiftDetectorStats:
    ref_pool_feats: np.ndarray
    sigmas: np.ndarray
    mu_mmd: float
    sigma_mmd: float
    mu_r_id: float
    sigma_r_id: float
    ref_centroid: np.ndarray
    mu_msp_id: float
    sigma_msp_id: float
    mu_ent_id: float
    sigma_ent_id: float
    lambda_drift: float = 1.0


class ShiftDetector:

    def __init__(self, ref_batch_size: int = 64, lambda_drift: float = 1.0, max_pool: int = 1000, seed: int = 42) -> None:
        self.ref_batch_size = ref_batch_size
        self.lambda_drift = lambda_drift
        self.max_pool = max_pool
        self.seed = seed
        self.stats: Optional[ShiftDetectorStats] = None

    def fit(self, clean_feats: np.ndarray, clean_logits: np.ndarray) -> "ShiftDetector":
        rng = np.random.default_rng(self.seed)
        n = len(clean_feats)
        perm = rng.permutation(n)

        half = n // 2
        pool_idx = perm[:half][: self.max_pool]
        batch_pool_idx = perm[half:]

        ref_pool = clean_feats[pool_idx].astype(np.float64)

        sub = ref_pool[: min(400, len(ref_pool))]
        dists = cdist(sub, sub, metric="euclidean")
        med = float(np.median(dists[dists > 0]))
        if med <= 1e-8:
            med = 1.0
        sigmas = med * np.array([0.25, 0.5, 1.0, 2.0, 4.0], dtype=np.float64)

        mmd_vals: List[float] = []
        r_bar_vals: List[float] = []
        msp_vals: List[float] = []
        ent_vals: List[float] = []

        bs = self.ref_batch_size
        n_batches = len(batch_pool_idx) // bs
        for i in range(n_batches):
            b_idx = batch_pool_idx[i * bs : (i + 1) * bs]
            b_feats = clean_feats[b_idx].astype(np.float64)
            b_logits = clean_logits[b_idx].astype(np.float64)

            mmd_vals.append(_rbf_mmd2(b_feats, ref_pool, sigmas))
            r_bar_vals.append(float(np.mean(np.linalg.norm(b_logits, axis=1))))

            probs = softmax_np(b_logits)
            msp_vals.append(float(np.mean(np.max(probs, axis=1))))
            ent_vals.append(float(np.mean(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))))

        self.stats = ShiftDetectorStats(
            ref_pool_feats=ref_pool,
            sigmas=sigmas,
            mu_mmd=float(np.mean(mmd_vals)),
            sigma_mmd=float(np.std(mmd_vals, ddof=1) + 1e-8),
            mu_r_id=float(np.mean(r_bar_vals)),
            sigma_r_id=float(np.std(r_bar_vals, ddof=1) + 1e-8),
            ref_centroid=np.mean(ref_pool, axis=0),
            mu_msp_id=float(np.mean(msp_vals)),
            sigma_msp_id=float(np.std(msp_vals, ddof=1) + 1e-8),
            mu_ent_id=float(np.mean(ent_vals)),
            sigma_ent_id=float(np.std(ent_vals, ddof=1) + 1e-8),
            lambda_drift=self.lambda_drift,
        )
        return self

    def score_subset(self, test_feats: np.ndarray, test_logits: np.ndarray, subsample_mmd: int = 1000) -> Dict[str, float]:
        assert self.stats is not None, "ShiftDetector must be fitted before scoring."
        st = self.stats

        rng = np.random.default_rng(self.seed)
        if len(test_feats) > subsample_mmd:
            sel = rng.choice(len(test_feats), size=subsample_mmd, replace=False)
            feats_eval = test_feats[sel].astype(np.float64)
        else:
            feats_eval = test_feats.astype(np.float64)

        raw_mmd = _rbf_mmd2(feats_eval, st.ref_pool_feats, st.sigmas)
        mmd_norm = (raw_mmd - st.mu_mmd) / st.sigma_mmd

        r_bar = float(np.mean(np.linalg.norm(test_logits.astype(np.float64), axis=1)))
        d_z = abs(r_bar - st.mu_r_id) / (st.sigma_r_id + 1e-8)

        shift_s = float(mmd_norm + st.lambda_drift * d_z)

        centroid_dist = float(np.linalg.norm(np.mean(test_feats.astype(np.float64), axis=0) - st.ref_centroid))
        probs = softmax_np(test_logits)
        msp_mean = float(np.mean(np.max(probs, axis=1)))
        ent_mean = float(np.mean(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)))
        msp_drift = abs(msp_mean - st.mu_msp_id) / (st.sigma_msp_id + 1e-8)
        ent_drift = abs(ent_mean - st.mu_ent_id) / (st.sigma_ent_id + 1e-8)

        return {
            "raw_mmd": float(raw_mmd),
            "mmd_norm": float(mmd_norm),
            "r_bar": float(r_bar),
            "d_z": float(d_z),
            "shift_score_S": shift_s,
            "fallback_centroid_dist": centroid_dist,
            "fallback_msp_drift": float(msp_drift),
            "fallback_ent_drift": float(ent_drift),
        }


@dataclass
class InversionGate:

    a: float = 0.0
    b: float = 1.0
    tau_inv: float = 0.0
    sigma: float = 1.0
    l2_reg: float = 1e-3

    def fit(self, shift_scores: np.ndarray, inversion_labels: np.ndarray) -> "InversionGate":
        s = np.asarray(shift_scores, dtype=np.float64)
        y = np.asarray(inversion_labels, dtype=np.float64)

        if np.all(y == 0):
            self.b = 1.0
            self.tau_inv = float("inf")
            self.sigma = 1.0
            self.a = float("-inf")
            return self
        if np.all(y == 1):
            self.b = 1.0
            self.tau_inv = float("-inf")
            self.sigma = 1.0
            self.a = float("inf")
            return self

        def nll(params: np.ndarray) -> float:
            a_val, b_val = params[0], params[1]
            z = np.clip(a_val + b_val * s, -40.0, 40.0)
            p = 1.0 / (1.0 + np.exp(-z))
            bce = -np.mean(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))
            reg = 0.5 * self.l2_reg * (b_val ** 2)
            return float(bce + reg)

        b0 = 1.0 / (float(np.std(s)) + 1e-6)
        a0 = -b0 * float(np.median(s))

        res = minimize(
            nll,
            x0=np.array([a0, max(b0, 1e-2)], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(None, None), (1e-4, None)],
        )
        self.a = float(res.x[0])
        self.b = float(res.x[1])
        self.tau_inv = float(-self.a / self.b)
        self.sigma = float(1.0 / self.b)
        return self

    def alpha(self, s: float) -> float:
        if np.isposinf(self.tau_inv):
            return 1.0
        if np.isneginf(self.tau_inv):
            return 0.0
        z = np.clip((float(s) - self.tau_inv) / self.sigma, -40.0, 40.0)
        return float(1.0 / (1.0 + np.exp(z)))

    def effective_temperature(self, s: float, t_id: float) -> Tuple[float, float]:
        a_val = self.alpha(s)
        t_eff = a_val * float(t_id) + (1.0 - a_val) * 1.0
        return float(t_eff), float(a_val)


@dataclass
class ShiftAdaptiveTemperatureGate:

    w: float = 0.0
    kappa: float = 1.0
    t_min: float = 1.0
    t_max: float = 10.0
    l2_reg: float = 1e-4

    def fit(self, shift_signals: np.ndarray, oracle_temperatures: np.ndarray, t_id: float) -> "ShiftAdaptiveTemperatureGate":
        u = np.maximum(np.asarray(shift_signals, dtype=np.float64), 0.0)
        t_orc = np.clip(np.asarray(oracle_temperatures, dtype=np.float64), self.t_min, self.t_max)
        y_log = np.log(t_orc / float(t_id))

        def objective(params: np.ndarray) -> float:
            w_val = float(params[0])
            k_val = float(np.exp(params[1]))
            pred = w_val * np.log1p(k_val * u)
            mse = float(np.mean((pred - y_log) ** 2))
            reg = self.l2_reg * (w_val ** 2 + 0.01 * (params[1] ** 2))
            return mse + reg

        best_res = None
        for init_w in [0.25, -0.25, 0.6]:
            for init_log_k in [-2.0, 0.0, 2.0]:
                res = minimize(
                    objective,
                    x0=np.array([init_w, init_log_k], dtype=np.float64),
                    method="L-BFGS-B",
                    bounds=[(-3.0, 3.0), (-6.0, 4.0)],
                )
                if best_res is None or res.fun < best_res.fun:
                    best_res = res

        self.w = float(best_res.x[0])
        self.kappa = float(np.exp(best_res.x[1]))
        return self

    def effective_temperature(self, shift_signal: float, t_id: float) -> float:
        u_pos = max(float(shift_signal), 0.0)
        scale = float(np.exp(np.clip(self.w * np.log1p(self.kappa * u_pos), -4.0, 4.0)))
        return float(np.clip(float(t_id) * scale, self.t_min, self.t_max))


def select_dual_regularized_temperature(
    cal_t_logits: np.ndarray,
    cal_t_labels: np.ndarray,
    cal_beta_logits: np.ndarray,
    cal_beta_labels: np.ndarray,
    beta_grid: List[float],
    n_bins: int = 15,
) -> Dict[str, object]:
    records = []
    best_record = None
    for beta in beta_grid:
        scaler = TemperatureScaler(beta=float(beta)).fit(cal_t_logits, cal_t_labels)
        probs_val = scaler.predict_proba(cal_beta_logits)
        ece_val = compute_ece(probs_val, cal_beta_labels, n_bins=n_bins)
        bs_val = compute_brier(probs_val, cal_beta_labels)
        nll_val = compute_nll(probs_val, cal_beta_labels)
        rec = {
            "beta": float(beta),
            "temperature": float(scaler.temperature),
            "cal_beta_ece": float(ece_val),
            "cal_beta_brier": float(bs_val),
            "cal_beta_nll": float(nll_val),
            "selection_score": float(bs_val + ece_val),
        }
        records.append(rec)
        if best_record is None or rec["selection_score"] < best_record["selection_score"]:
            best_record = rec

    return {
        "best": best_record,
        "ablation": records,
    }
