"""Phase 4 (method E): split conformal prediction (Vovk et al. 2005; Angelopoulos & Bates 2021).

Given a non-conformity score s(x, y) computed on n calibration images,
    q_hat = the ceil((n + 1)(1 - alpha)) / n  empirical quantile of the calibration scores,
and the prediction set C(x) = { y : s(x, y) <= q_hat }. If calibration and test images are
exchangeable, P(y_test in C(x_test)) >= 1 - alpha (marginal, finite-sample). Under
distribution shift (external datasets) the guarantee does not hold; coverage is MEASURED.

Scores:
- LAC / "THR" (Sadinle et al. 2019):  s = 1 - p_y. Smallest average sets.
- APS (Romano, Sesia & Candes 2020):  s = sum of the probabilities ranked above y, plus
  u * p_y with u ~ U(0, 1) (randomised, exact coverage). randomised=False uses u = 1, which
  is conservative (sets can only grow). Sets adapt to how hard the image is.
"""
from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores, alpha: float) -> float:
    s = np.asarray(scores, float)
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:  # not enough calibration points for this alpha: the set must be everything
        return float("inf")
    return float(np.sort(s)[k - 1])


# ---------------------------------------------------------------- LAC
def lac_scores(probs, labels) -> np.ndarray:
    return 1.0 - probs[np.arange(len(labels)), labels]


def lac_sets(probs, qhat: float) -> np.ndarray:
    return (1.0 - probs) <= qhat


# ---------------------------------------------------------------- APS
def _aps_all(probs, u):
    """APS score of EVERY class for every image, shape (n, K)."""
    order = np.argsort(-probs, axis=1, kind="mergesort")
    sorted_p = np.take_along_axis(probs, order, axis=1)
    before = np.cumsum(sorted_p, axis=1) - sorted_p           # mass strictly above each rank
    s_sorted = before + u[:, None] * sorted_p
    s = np.empty_like(s_sorted)
    np.put_along_axis(s, order, s_sorted, axis=1)
    return s


def _u(n, randomised, seed):
    return np.random.default_rng(seed).uniform(size=n) if randomised else np.ones(n)


def aps_scores(probs, labels, randomised: bool = True, seed: int = 0) -> np.ndarray:
    s = _aps_all(probs, _u(len(probs), randomised, seed))
    return s[np.arange(len(labels)), labels]


def aps_sets(probs, qhat: float, randomised: bool = True, seed: int = 1) -> np.ndarray:
    return _aps_all(probs, _u(len(probs), randomised, seed)) <= qhat


# "aps" follows PHASE4_HANDOFF.md 4.2: cumulative mass up to AND including the true class
# (u = 1, deterministic, conservative: coverage >= target, sometimes above it).
# "aps_rand" is the randomised version of Romano et al. (2020), whose coverage is closer to exact.
METHODS = {
    "lac": (lambda p, y: lac_scores(p, y), lambda p, q: lac_sets(p, q)),
    "aps": (lambda p, y: aps_scores(p, y, False), lambda p, q: aps_sets(p, q, False)),
    "aps_rand": (lambda p, y: aps_scores(p, y, True, 0), lambda p, q: aps_sets(p, q, True, 1)),
}


def calibrate(method: str, cal_probs, cal_labels, alpha: float) -> float:
    return conformal_quantile(METHODS[method][0](cal_probs, cal_labels), alpha)


def predict_sets(method: str, probs, qhat: float) -> np.ndarray:
    return METHODS[method][1](probs, qhat)


def set_metrics(sets: np.ndarray, labels=None) -> dict:
    size = sets.sum(1)
    out = {"n": int(len(sets)), "mean_size": float(size.mean()), "median_size": float(np.median(size)),
           "frac_empty": float((size == 0).mean()), "frac_singleton": float((size == 1).mean()),
           "frac_size_ge3": float((size >= 3).mean())}
    if labels is not None and len(labels):
        hit = sets[np.arange(len(labels)), labels]
        out["coverage"] = float(hit.mean())
        per_class = [hit[labels == c].mean() for c in np.unique(labels)]
        out["min_class_coverage"] = float(min(per_class))
        single = size == 1
        out["singleton_accuracy"] = float(hit[single].mean()) if single.any() else float("nan")
    return out
