from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from src.calibration.methods import TemperatureScaler
from src.evaluation.metrics import softmax_np


class TomaniPerturbationCalibrator:

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(
        self,
        clean_logits: np.ndarray,
        clean_labels: np.ndarray,
        perturbed_logits: np.ndarray,
        perturbed_labels: np.ndarray,
    ) -> "TomaniPerturbationCalibrator":
        pooled_logits = np.concatenate([clean_logits, perturbed_logits], axis=0)
        pooled_labels = np.concatenate([clean_labels, perturbed_labels], axis=0)
        ts = TemperatureScaler(beta=0.0).fit(pooled_logits, pooled_labels)
        self.temperature = float(ts.temperature)
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return softmax_np(logits, temperature=self.temperature)


class SplineCalibrator:

    def __init__(self, n_knots: int = 6, c_reg: float = 10.0, clip_eps: float = 1e-7) -> None:
        self.n_knots = int(n_knots)
        self.c_reg = float(c_reg)
        self.clip_eps = float(clip_eps)
        self.class_models: List[object] = []
        self.num_classes: int = 0

    def _to_log_odds(self, probs_col: np.ndarray) -> np.ndarray:
        p = np.clip(probs_col, self.clip_eps, 1.0 - self.clip_eps)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "SplineCalibrator":
        probs = softmax_np(logits, temperature=1.0)
        self.num_classes = probs.shape[1]
        self.class_models = []

        for c in range(self.num_classes):
            x_c = self._to_log_odds(probs[:, c])
            y_c = (labels == c).astype(np.int32)
            pipe = make_pipeline(
                SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile", extrapolation="linear"),
                LogisticRegression(C=self.c_reg, max_iter=1000),
            )
            pipe.fit(x_c, y_c)
            self.class_models.append(pipe)

        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        probs = softmax_np(logits, temperature=1.0)
        calibrated = np.zeros_like(probs, dtype=np.float64)

        for c, pipe in enumerate(self.class_models):
            x_c = self._to_log_odds(probs[:, c])
            calibrated[:, c] = pipe.predict_proba(x_c)[:, 1]

        row_sums = np.sum(calibrated, axis=1, keepdims=True)
        return calibrated / np.maximum(row_sums, 1e-12)


class YuRegressionTS:

    def __init__(
        self,
        alphas: Tuple[float, ...] = (0.1, 1.0, 10.0, 50.0, 100.0),
        t_min: float = 1.0,
        t_max: float = 10.0,
    ) -> None:
        self.alphas = tuple(float(a) for a in alphas)
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.model = None
        self.selected_alpha: float = 1.0

    def fit(self, shift_features: np.ndarray, oracle_temperatures: np.ndarray) -> "YuRegressionTS":
        x = np.asarray(shift_features, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        y = np.clip(np.asarray(oracle_temperatures, dtype=np.float64), self.t_min, self.t_max)
        pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=self.alphas))
        pipe.fit(x, y)
        self.model = pipe
        self.selected_alpha = float(pipe.named_steps["ridgecv"].alpha_)
        return self

    def effective_temperature(self, shift_feature_vec: np.ndarray) -> float:
        x = np.asarray(shift_feature_vec, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        t_pred = float(self.model.predict(x)[0])
        return float(np.clip(t_pred, self.t_min, self.t_max))


def split_oracle_ts_predict(
    logits: np.ndarray,
    labels: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    lg = np.asarray(logits, dtype=np.float64)
    lb = np.asarray(labels, dtype=np.int64)
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=int(seed))
    probs_oof = np.zeros_like(lg, dtype=np.float64)
    fold_temps: List[float] = []

    for fit_idx, eval_idx in skf.split(lg, lb):
        ts = TemperatureScaler(beta=0.0).fit(lg[fit_idx], lb[fit_idx])
        fold_temps.append(float(ts.temperature))
        probs_oof[eval_idx] = ts.predict_proba(lg[eval_idx])

    info = {
        "t_fold_a": fold_temps[0],
        "t_fold_b": fold_temps[1],
        "t_applied": 0.5 * (fold_temps[0] + fold_temps[1]),
        "t_fold_abs_diff": abs(fold_temps[0] - fold_temps[1]),
    }
    return probs_oof, info
