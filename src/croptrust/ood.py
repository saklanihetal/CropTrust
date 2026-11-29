"""Phase 3: OOD scores (design section 5, methods A, B, C1, C2).

Convention for every score: HIGHER = more in-distribution (more familiar). OOD detection
then means "flag the image when its score is below a threshold".

| method | score | fitted on | reference |
|---|---|---|---|
| msp         | max softmax probability, T = 1          | nothing        | Hendrycks & Gimpel (2017) |
| energy      | T * logsumexp(logits / T)  (= -energy)  | nothing, T = 1 | Liu et al. (2020) |
| knn         | -(distance to k-th nearest L2-normalised training feature) | train features | Sun et al. (2022) |
| mahalanobis | -(min over classes of the Mahalanobis distance, shared covariance) | train features | Lee et al. (2018) |

Pure NumPy, so it runs on CPU from the cached features (croptrust.features).
"""
from __future__ import annotations

import numpy as np


def _logsumexp(z: np.ndarray, axis: int = 1) -> np.ndarray:
    m = z.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def msp_score(logits: np.ndarray) -> np.ndarray:
    """A. Maximum softmax probability (uncalibrated, T = 1, as in the original baseline)."""
    return softmax(logits).max(axis=1)


def energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """B. Negative free energy: -E(x) = T * logsumexp(f(x) / T). Higher = more familiar."""
    z = np.asarray(logits, dtype=np.float64)
    return temperature * _logsumexp(z / temperature, axis=1)


def l2_normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class KNNScorer:
    """C1. Deep nearest neighbours (Sun et al. 2022): distance from the L2-normalised test
    feature to its k-th nearest L2-normalised training feature. Exact search, in blocks:
    O(n_query * n_train * d) time, O(block * n_train) memory. No index approximation."""

    def __init__(self, k: int = 50, block: int = 1024):
        self.k, self.block = int(k), int(block)

    def fit(self, train_features: np.ndarray) -> "KNNScorer":
        self.bank = l2_normalise(train_features)
        if self.k > len(self.bank):
            raise ValueError(f"k={self.k} > number of training features {len(self.bank)}")
        return self

    def kth_similarities(self, features: np.ndarray, ks) -> dict[int, np.ndarray]:
        """Cosine similarity to the k-th neighbour for several k at once (one pass)."""
        q = l2_normalise(features)
        ks = sorted(set(int(k) for k in ks))
        kmax = ks[-1]
        out = {k: np.empty(len(q), dtype=np.float32) for k in ks}
        for i in range(0, len(q), self.block):
            sim = q[i:i + self.block] @ self.bank.T                       # (b, n_train)
            top = -np.partition(-sim, kmax - 1, axis=1)[:, :kmax]          # k largest, unordered
            top = -np.sort(-top, axis=1)                                   # descending
            for k in ks:
                out[k][i:i + self.block] = top[:, k - 1]
        return out

    @staticmethod
    def _to_score(sim: np.ndarray) -> np.ndarray:
        # ||a - b|| for unit vectors = sqrt(2 - 2 cos); negate so higher = more familiar
        return -np.sqrt(np.maximum(2.0 - 2.0 * sim.astype(np.float64), 0.0))

    def score(self, features: np.ndarray) -> np.ndarray:
        return self._to_score(self.kth_similarities(features, [self.k])[self.k])

    def score_many_k(self, features: np.ndarray, ks) -> dict[int, np.ndarray]:
        return {k: self._to_score(s) for k, s in self.kth_similarities(features, ks).items()}


class MahalanobisScorer:
    """C2. Class-conditional Gaussians with one shared covariance (Lee et al. 2018, applied to
    the penultimate layer only; no input pre-processing, no feature ensemble).

    mu_c = mean of class-c training features; Sigma = (1/N) sum_i (f_i - mu_{y_i})(f_i - mu_{y_i})^T.
    The precision matrix is the pseudo-inverse of Sigma (as sklearn's EmpiricalCovariance).
    score(x) = -min_c (f - mu_c)^T Sigma^+ (f - mu_c).
    """

    def __init__(self, normalise: bool = False):
        self.normalise = normalise

    def _prep(self, f):
        return l2_normalise(f).astype(np.float64) if self.normalise else np.asarray(f, np.float64)

    def fit(self, train_features: np.ndarray, labels: np.ndarray, n_classes: int) -> "MahalanobisScorer":
        f = self._prep(train_features)
        labels = np.asarray(labels)
        present = [c for c in range(n_classes) if (labels == c).any()]
        if len(present) != n_classes:
            raise ValueError(f"classes without training features: {sorted(set(range(n_classes)) - set(present))}")
        self.means = np.stack([f[labels == c].mean(axis=0) for c in range(n_classes)])
        centred = f - self.means[labels]
        cov = centred.T @ centred / len(f)
        self.precision = np.linalg.pinv(cov, hermitian=True)
        self._mPm = np.einsum("cd,de,ce->c", self.means, self.precision, self.means)
        return self

    def distances(self, features: np.ndarray, block: int = 4096) -> np.ndarray:
        """Squared Mahalanobis distance to every class mean, shape (n, n_classes)."""
        f = self._prep(features)
        out = np.empty((len(f), len(self.means)))
        for i in range(0, len(f), block):
            fb = f[i:i + block]
            fP = fb @ self.precision
            out[i:i + block] = (np.einsum("nd,nd->n", fP, fb)[:, None]
                                - 2.0 * fP @ self.means.T + self._mPm[None, :])
        return np.maximum(out, 0.0)

    def score(self, features: np.ndarray) -> np.ndarray:
        return -self.distances(features).min(axis=1)
