"""Phase 3: OOD detection metrics. In-distribution (ID) images are the POSITIVE class and
scores follow the croptrust.ood convention (higher = more familiar).

- AUROC: probability that a random ID image scores higher than a random OOD image
  (Mann-Whitney U with average ranks for ties). O(n log n).
- AUPR-In / AUPR-Out: average precision with ID / OOD as the positive class.
- FPR@95%TPR: threshold keeps 95% of ID images; fraction of OOD images also kept.
- Percentile bootstrap 95% confidence intervals (ID and OOD resampled independently).
"""
from __future__ import annotations

import numpy as np


def _rank_average(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    # boundaries of tie blocks
    starts = np.r_[0, np.flatnonzero(np.diff(xs)) + 1]
    ends = np.r_[starts[1:], len(xs)]
    avg = (starts + ends + 1) / 2.0  # 1-based average rank of each block
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


def auroc(id_scores, ood_scores) -> float:
    a, b = np.asarray(id_scores, float), np.asarray(ood_scores, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    r = _rank_average(np.r_[a, b])
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def average_precision(pos_scores, neg_scores) -> float:
    """AP with `pos` as the positive class, higher score = more positive (step-wise, no
    interpolation, as sklearn.average_precision_score)."""
    p, n = np.asarray(pos_scores, float), np.asarray(neg_scores, float)
    if len(p) == 0:
        return float("nan")
    s = np.r_[p, n]
    y = np.r_[np.ones(len(p)), np.zeros(len(n))]
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last index of each distinct score
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / len(p)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def threshold_at_tpr(id_scores, tpr: float = 0.95) -> float:
    """Score threshold that keeps (at least) `tpr` of the ID images: accept if score >= thr."""
    a = np.sort(np.asarray(id_scores, float))
    k = int(np.floor((1.0 - tpr) * len(a)))
    return float(a[min(k, len(a) - 1)])


def fpr_at_tpr(id_scores, ood_scores, tpr: float = 0.95) -> float:
    thr = threshold_at_tpr(id_scores, tpr)
    return float((np.asarray(ood_scores, float) >= thr).mean())


METRICS = {
    "auroc": auroc,
    "aupr_in": lambda i, o: average_precision(i, o),
    "aupr_out": lambda i, o: average_precision(-np.asarray(o, float), -np.asarray(i, float)),
    "fpr95": lambda i, o: fpr_at_tpr(i, o, 0.95),
}


def bootstrap_ci(fn, id_scores, ood_scores, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(id_scores, float), np.asarray(ood_scores, float)
    vals = np.array([fn(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))])
                     for _ in range(n_boot)])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def evaluate(id_scores, ood_scores, n_boot: int = 1000, seed: int = 0) -> dict:
    out = {}
    for name, fn in METRICS.items():
        out[name] = fn(id_scores, ood_scores)
        if n_boot and name in ("auroc", "fpr95"):
            out[f"{name}_ci_low"], out[f"{name}_ci_high"] = bootstrap_ci(fn, id_scores, ood_scores, n_boot, seed)
    return out
