from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
    return_bins: bool = False,
) -> float | Tuple[float, Dict[str, np.ndarray]]:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.clip(np.digitize(confidences, bin_boundaries[1:-1], right=True), 0, n_bins - 1)

    n = len(labels)
    ece = 0.0
    bin_accs = np.zeros(n_bins, dtype=np.float64)
    bin_confs = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    for b in range(n_bins):
        mask = bin_indices == b
        cnt = int(np.sum(mask))
        bin_counts[b] = cnt
        if cnt > 0:
            bin_accs[b] = float(np.mean(accuracies[mask]))
            bin_confs[b] = float(np.mean(confidences[mask]))
            ece += (cnt / n) * abs(bin_accs[b] - bin_confs[b])

    if return_bins:
        return float(ece), {
            "bin_edges": bin_boundaries,
            "bin_accs": bin_accs,
            "bin_confs": bin_confs,
            "bin_counts": bin_counts,
        }
    return float(ece)


def compute_adaece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    order = np.argsort(confidences, kind="mergesort")
    bins = np.array_split(order, int(n_bins))
    n = len(labels)
    ada_ece = 0.0
    for b_idx in bins:
        cnt = len(b_idx)
        if cnt > 0:
            ada_ece += (cnt / n) * abs(float(np.mean(accuracies[b_idx])) - float(np.mean(confidences[b_idx])))
    return float(ada_ece)


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    n, k = probs.shape
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_nll(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    n = len(labels)
    p_true = np.clip(probs[np.arange(n), labels], eps, 1.0)
    return float(-np.mean(np.log(p_true)))


def compute_accuracy(probs: np.ndarray, labels: np.ndarray) -> float:
    preds = np.argmax(probs, axis=1)
    return float(np.mean(preds == labels))


def compute_misclassification_auroc(probs: np.ndarray, labels: np.ndarray) -> float:
    confidences = np.max(probs, axis=1)
    correct = (np.argmax(probs, axis=1) == labels).astype(np.int32)
    if len(np.unique(correct)) < 2:
        return float("nan")
    return float(roc_auc_score(correct, confidences))


def evaluate_all_metrics(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    return {
        "accuracy": compute_accuracy(probs, labels),
        "ece": compute_ece(probs, labels, n_bins=n_bins),
        "brier": compute_brier(probs, labels),
        "nll": compute_nll(probs, labels),
        "miscls_auroc": compute_misclassification_auroc(probs, labels),
        "mean_confidence": float(np.mean(np.max(probs, axis=1))),
    }


def _fast_ece_from_prebinned(
    bin_idx: np.ndarray,
    confidences: np.ndarray,
    correct: np.ndarray,
    weights: np.ndarray,
    n_bins: int,
) -> float:
    n = float(np.sum(weights))
    bin_acc_sum = np.bincount(bin_idx, weights=weights * correct, minlength=n_bins)
    bin_conf_sum = np.bincount(bin_idx, weights=weights * confidences, minlength=n_bins)
    return float(np.sum(np.abs(bin_acc_sum - bin_conf_sum)) / n)


def paired_bootstrap_delta(
    probs_cal: np.ndarray,
    probs_raw: np.ndarray,
    labels: np.ndarray,
    n_boot: int = 1000,
    n_bins: int = 15,
    ci_level: float = 0.95,
    seed: int = 12345,
) -> Dict[str, Any]:
    n, k = probs_raw.shape
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    conf_cal = np.max(probs_cal, axis=1)
    corr_cal = (np.argmax(probs_cal, axis=1) == labels).astype(np.float64)
    bins_cal = np.clip(np.digitize(conf_cal, bin_edges[1:-1], right=True), 0, n_bins - 1)

    conf_raw = np.max(probs_raw, axis=1)
    corr_raw = (np.argmax(probs_raw, axis=1) == labels).astype(np.float64)
    bins_raw = np.clip(np.digitize(conf_raw, bin_edges[1:-1], right=True), 0, n_bins - 1)

    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), labels] = 1.0
    brier_i_cal = np.sum((probs_cal - one_hot) ** 2, axis=1)
    brier_i_raw = np.sum((probs_raw - one_hot) ** 2, axis=1)
    brier_diff_i = brier_i_cal - brier_i_raw

    p_true_cal = np.clip(probs_cal[np.arange(n), labels], 1e-12, 1.0)
    p_true_raw = np.clip(probs_raw[np.arange(n), labels], 1e-12, 1.0)
    nll_diff_i = (-np.log(p_true_cal)) - (-np.log(p_true_raw))

    point_ece_cal = compute_ece(probs_cal, labels, n_bins=n_bins)
    point_ece_raw = compute_ece(probs_raw, labels, n_bins=n_bins)
    point_delta_ece = point_ece_cal - point_ece_raw
    point_delta_brier = float(np.mean(brier_diff_i))
    point_delta_nll = float(np.mean(nll_diff_i))

    rng = np.random.default_rng(seed)
    delta_eces = np.empty(n_boot, dtype=np.float64)
    delta_briers = np.empty(n_boot, dtype=np.float64)
    delta_nlls = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        counts = np.bincount(idx, minlength=n).astype(np.float64)
        ece_c = _fast_ece_from_prebinned(bins_cal, conf_cal, corr_cal, counts, n_bins)
        ece_r = _fast_ece_from_prebinned(bins_raw, conf_raw, corr_raw, counts, n_bins)
        delta_eces[b] = ece_c - ece_r
        delta_briers[b] = float(np.dot(counts, brier_diff_i) / n)
        delta_nlls[b] = float(np.dot(counts, nll_diff_i) / n)

    alpha = 1.0 - ci_level
    ece_lo, ece_hi = np.quantile(delta_eces, [alpha / 2.0, 1.0 - alpha / 2.0])
    bs_lo, bs_hi = np.quantile(delta_briers, [alpha / 2.0, 1.0 - alpha / 2.0])
    nll_lo, nll_hi = np.quantile(delta_nlls, [alpha / 2.0, 1.0 - alpha / 2.0])

    return {
        "delta_ece": float(point_delta_ece),
        "delta_ece_ci_low": float(ece_lo),
        "delta_ece_ci_high": float(ece_hi),
        "inversion_ece_confirmed": bool(ece_lo > 0.0),
        "delta_brier": float(point_delta_brier),
        "delta_brier_ci_low": float(bs_lo),
        "delta_brier_ci_high": float(bs_hi),
        "inversion_brier_confirmed": bool(bs_lo > 0.0),
        "delta_nll": float(point_delta_nll),
        "delta_nll_ci_low": float(nll_lo),
        "delta_nll_ci_high": float(nll_hi),
        "inversion_nll_confirmed": bool(nll_lo > 0.0),
    }


def cluster_bootstrap_spearman(
    x: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    ci_level: float = 0.95,
    seed: int = 12345,
) -> Dict[str, Any]:
    from scipy.stats import spearmanr

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    c_arr = np.asarray(clusters)
    uniq = np.unique(c_arr)
    cluster_indices = [np.where(c_arr == u)[0] for u in uniq]

    point_rho = float(spearmanr(x_arr, y_arr).statistic)
    rng = np.random.default_rng(seed)
    boot_rhos = np.empty(n_boot, dtype=np.float64)
    n_c = len(cluster_indices)
    for b in range(n_boot):
        chosen = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([cluster_indices[i] for i in chosen])
        boot_rhos[b] = float(spearmanr(x_arr[idx], y_arr[idx]).statistic)

    alpha = 1.0 - ci_level
    lo, hi = np.nanquantile(boot_rhos, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "spearman_rho": point_rho,
        "cluster_ci_low": float(lo),
        "cluster_ci_high": float(hi),
        "n_clusters": int(n_c),
        "n_boot": int(n_boot),
    }
