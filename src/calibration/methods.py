"""Post-hoc calibration baselines: TS, ETS (Zhang et al., 2020), Isotonic, and Oracle TS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

from src.evaluation.metrics import compute_brier, compute_nll, softmax_np


@dataclass
class TemperatureScaler:
    """Single-parameter Temperature Scaling with optional Brier regularization:
    L_cal = NLL + beta * BS
    """

    temperature: float = 1.0
    beta: float = 0.0

    def fit(self, logits: np.ndarray, labels: np.ndarray, max_iter: int = 100) -> "TemperatureScaler":
        def objective(log_t: np.ndarray) -> float:
            t = float(np.exp(log_t[0]))
            probs = softmax_np(logits, temperature=t)
            loss = compute_nll(probs, labels)
            if self.beta > 0.0:
                loss += self.beta * compute_brier(probs, labels)
            return loss

        res = minimize(
            objective,
            x0=np.array([0.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(-4.0, 4.0)],
            options={"maxiter": max_iter},
        )
        self.temperature = float(np.exp(res.x[0]))
        return self

    def predict_proba(self, logits: np.ndarray, temperature_override: Optional[float] = None) -> np.ndarray:
        t = self.temperature if temperature_override is None else float(temperature_override)
        return softmax_np(logits, temperature=t)


@dataclass
class EnsembleTemperatureScaler:
    """Ensemble Temperature Scaling (ETS) from Zhang et al. (2020, Mix-n-Match, ICML 2020):
    p_ETS(z) = w1 * softmax(z / T) + w2 * softmax(z) + w3 * (1 / K)
    subject to w1, w2, w3 >= 0 and w1 + w2 + w3 = 1.
    """

    temperature: float = 1.0
    weights: Tuple[float, float, float] = (1.0, 0.0, 0.0)

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "EnsembleTemperatureScaler":
        ts = TemperatureScaler(beta=0.0).fit(logits, labels)
        self.temperature = ts.temperature

        p_ts = softmax_np(logits, temperature=self.temperature)
        p_raw = softmax_np(logits, temperature=1.0)
        k = logits.shape[1]
        p_uni = np.full_like(p_raw, 1.0 / k)

        def loss_fn(w: np.ndarray) -> float:
            p = w[0] * p_ts + w[1] * p_raw + w[2] * p_uni
            return compute_brier(p, labels)

        res = minimize(
            loss_fn,
            x0=np.array([0.8, 0.1, 0.1], dtype=np.float64),
            method="SLSQP",
            bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        w = np.clip(res.x, 0.0, 1.0)
        w = w / np.sum(w)
        self.weights = (float(w[0]), float(w[1]), float(w[2]))
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        p_ts = softmax_np(logits, temperature=self.temperature)
        p_raw = softmax_np(logits, temperature=1.0)
        p_uni = np.full_like(p_raw, 1.0 / logits.shape[1])
        w1, w2, w3 = self.weights
        probs = w1 * p_ts + w2 * p_raw + w3 * p_uni
        return probs / np.sum(probs, axis=1, keepdims=True)


class MulticlassIsotonicCalibrator:
    """One-vs-rest multi-class Isotonic Regression (Zadrozny & Elkan, 2002)."""

    def __init__(self) -> None:
        self.calibrators: List[IsotonicRegression] = []
        self.num_classes: int = 0

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "MulticlassIsotonicCalibrator":
        probs = softmax_np(logits, temperature=1.0)
        self.num_classes = probs.shape[1]
        self.calibrators = []
        for c in range(self.num_classes):
            ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            y_bin = (labels == c).astype(np.float64)
            ir.fit(probs[:, c], y_bin)
            self.calibrators.append(ir)
        return self

    def predict_proba(self, logits: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        probs = softmax_np(logits, temperature=1.0)
        calibrated = np.zeros_like(probs)
        for c, ir in enumerate(self.calibrators):
            calibrated[:, c] = ir.predict(probs[:, c])
        row_sums = np.sum(calibrated, axis=1, keepdims=True)
        zero_mask = (row_sums <= eps).squeeze(-1)
        if np.any(zero_mask):
            calibrated[zero_mask] = 1.0 / self.num_classes
            row_sums = np.sum(calibrated, axis=1, keepdims=True)
        return calibrated / row_sums


def fit_oracle_ts(logits_target: np.ndarray, labels_target: np.ndarray) -> Tuple[float, np.ndarray]:
    """Upper-bound Oracle TS tuned directly on target subset."""
    ts = TemperatureScaler(beta=0.0).fit(logits_target, labels_target)
    return ts.temperature, ts.predict_proba(logits_target)
