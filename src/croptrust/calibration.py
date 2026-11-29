"""Phase 4 (method D): temperature scaling and calibration metrics (Guo et al. 2017).

Temperature scaling divides every logit by one scalar T > 0 fitted to minimise the negative
log-likelihood on held-out data (the validation split, design section 3). It never changes
the predicted class, so accuracy is unchanged; only confidence changes.

The NLL is convex in beta = 1/T (logits * beta is linear in beta and logsumexp is convex),
so a safeguarded Newton iteration on beta finds the global minimum exactly, with no learning
rate to tune:
    dNLL/dbeta   = mean_i( E_{p_beta}[z_i] - z_{i,y_i} )
    d2NLL/dbeta2 = mean_i( Var_{p_beta}[z_i] )  >= 0
"""
from __future__ import annotations

import numpy as np


def softmax(logits, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax of logits / temperature (float64)."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits, labels, temperature: float = 1.0) -> float:
    p = softmax(logits, temperature)
    return float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-300, None)).mean())


def fit_temperature(logits, labels, max_iter: int = 100, tol: float = 1e-10) -> float:
    z = np.asarray(logits, np.float64)
    y = np.asarray(labels)
    zy = z[np.arange(len(y)), y]
    beta = 1.0
    for _ in range(max_iter):
        p = softmax(z * beta)
        ez = (p * z).sum(1)
        grad = float((ez - zy).mean())
        hess = float((p * z * z).sum(1).mean() - (ez * ez).mean())
        if abs(grad) < tol:
            break
        step = grad / hess if hess > 1e-12 else np.sign(grad) * 0.5 * beta
        new = beta - step
        if new <= 0:            # stay in the valid region (T > 0)
            new = beta / 2
        # backtrack if the NLL did not decrease (guards against tiny curvature)
        f_old = nll(z, y, 1.0 / beta)
        while nll(z, y, 1.0 / new) > f_old + 1e-12 and abs(new - beta) > 1e-12:
            new = (new + beta) / 2
        if abs(new - beta) < 1e-12:
            break
        beta = new
    return float(1.0 / beta)


def brier(probs, labels) -> float:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(((probs - onehot) ** 2).sum(1).mean())


def _bins_equal_width(conf, n_bins):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)  # bins (lo, hi]
    return [np.flatnonzero(idx == b) for b in range(n_bins)]


def _bins_equal_mass(conf, n_bins):
    return [b for b in np.array_split(np.argsort(conf, kind="mergesort"), n_bins) if len(b)]


def reliability(probs, labels, n_bins: int = 15, scheme: str = "width") -> list[dict]:
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    bins = _bins_equal_width(conf, n_bins) if scheme == "width" else _bins_equal_mass(conf, n_bins)
    return [{"n": int(len(b)), "confidence": float(conf[b].mean()), "accuracy": float(correct[b].mean())}
            for b in bins if len(b)]


def ece(probs, labels, n_bins: int = 15, scheme: str = "width") -> float:
    """Expected calibration error (top-label). scheme='width': Guo et al. 15 equal-width bins;
    scheme='mass': equal-mass (adaptive) bins, less sensitive to empty high-confidence bins."""
    rel = reliability(probs, labels, n_bins, scheme)
    n = len(labels)
    return float(sum(r["n"] / n * abs(r["accuracy"] - r["confidence"]) for r in rel))


def mce(probs, labels, n_bins: int = 15) -> float:
    rel = reliability(probs, labels, n_bins, "width")
    return float(max(abs(r["accuracy"] - r["confidence"]) for r in rel)) if rel else float("nan")


def calibration_metrics(logits, labels, temperature: float = 1.0) -> dict:
    p = softmax(logits, temperature)
    return {"n": int(len(labels)), "accuracy": float((p.argmax(1) == labels).mean()),
            "mean_confidence": float(p.max(1).mean()), "nll": nll(logits, labels, temperature),
            "brier": brier(p, labels), "ece_15_width": ece(p, labels, 15, "width"),
            "ece_15_mass": ece(p, labels, 15, "mass"), "mce_15": mce(p, labels, 15)}
