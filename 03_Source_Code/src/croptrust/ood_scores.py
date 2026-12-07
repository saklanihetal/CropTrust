"""Phase 3: OOD scoring methods (configs/decisions.md section 9).

All four operate on the cached arrays from croptrust.extract_features (logits.npy,
features.npy, rows.csv), never re-running the model. Each returns a 1-D array where
HIGHER = more in-distribution ("familiar"), so every method shares one AUROC/FPR@95TPR
convention regardless of its native scale.

  softmax_confidence   max softmax probability                         (no fitting)
  energy_score         -T * logsumexp(logits / T), negated so higher = more familiar
  knn_distance         negative distance to k-th nearest normalised train feature
  mahalanobis_distance negative min class-conditional Mahalanobis distance
"""
from __future__ import annotations

import numpy as np


def softmax_confidence(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    probs = e / e.sum(axis=1, keepdims=True)
    return probs.max(axis=1)


def energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    m = z.max(axis=1, keepdims=True)
    logsumexp = (m.squeeze(1) + np.log(np.exp(z - m).sum(axis=1)))
    energy = -temperature * logsumexp
    return -energy  # higher = more familiar (lower energy = more familiar)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norm, 1e-12, None)


class KNNDistanceScorer:
    """Fit on normalised in-distribution training features; score = negative distance to the
    k-th nearest neighbour (Sun et al. 2022). Exact brute-force search (fine at this dataset
    size; swap for an ANN index if train features grow much larger)."""

    def __init__(self, k: int = 10):
        self.k = k
        self.train_features: np.ndarray | None = None

    def fit(self, train_features: np.ndarray) -> "KNNDistanceScorer":
        self.train_features = _l2_normalize(train_features)
        return self

    def score(self, features: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        """Processes `features` in batches so the (batch_size x n_train) similarity matrix
        stays small; a single (n_query x n_train) matrix for ~75k query x ~35k train points
        would need tens of GB and OOM on a standard Kaggle instance."""
        if self.train_features is None:
            raise RuntimeError("call fit() first")
        f = _l2_normalize(features)
        k = min(self.k, self.train_features.shape[0])
        out = np.empty(f.shape[0], dtype=np.float64)
        for start in range(0, f.shape[0], batch_size):
            end = start + batch_size
            batch = f[start:end]
            # pairwise L2 distance via ||a-b||^2 = 2 - 2*cos_sim (both unit-norm here)
            sims = batch @ self.train_features.T  # (batch, n_train) cosine similarity, in [-1, 1]
            dists = np.sqrt(np.clip(2 - 2 * sims, 0, None))
            kth = np.partition(dists, k - 1, axis=1)[:, k - 1]
            out[start:end] = -kth
        return out


class MahalanobisScorer:
    """Class-conditional Gaussians with a shared, shrinkage-regularised covariance, fit on
    normalised in-distribution training features (Lee et al. 2018). Score = negative of the
    minimum per-class Mahalanobis distance."""

    def __init__(self):
        self.means: np.ndarray | None = None
        self.precision: np.ndarray | None = None

    def fit(self, train_features: np.ndarray, train_labels: np.ndarray) -> "MahalanobisScorer":
        from sklearn.covariance import LedoitWolf

        f = _l2_normalize(train_features)
        classes = np.unique(train_labels)
        self.classes_ = classes
        self.means = np.stack([f[train_labels == c].mean(axis=0) for c in classes])
        centered = f - self.means[np.searchsorted(classes, train_labels)]
        self.precision = LedoitWolf().fit(centered).precision_
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        if self.means is None:
            raise RuntimeError("call fit() first")
        f = _l2_normalize(features)
        dists = np.stack([
            np.einsum("ij,jk,ik->i", f - mu, self.precision, f - mu) for mu in self.means
        ], axis=1)
        return -dists.min(axis=1)


def all_scores(logits: np.ndarray, features: np.ndarray, knn: KNNDistanceScorer,
               maha: MahalanobisScorer) -> dict[str, np.ndarray]:
    """Convenience: every method's score for one cached (logits, features) pair."""
    return {
        "softmax_confidence": softmax_confidence(logits),
        "energy": energy_score(logits),
        "knn_distance": knn.score(features),
        "mahalanobis": maha.score(features),
    }
