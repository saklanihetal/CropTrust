"""Phase 3 unit tests on synthetic arrays (no images, no torch, no real dataset statistics)."""
import numpy as np
import pytest

from croptrust.ood import KNNScorer, MahalanobisScorer, energy_score, msp_score, softmax
from croptrust.ood_metrics import (auroc, average_precision, bootstrap_ci, evaluate, fpr_at_tpr,
                                   threshold_at_tpr)


def test_auroc_extremes_and_ties():
    assert auroc([2, 3, 4], [0, 1]) == 1.0
    assert auroc([0, 1], [2, 3, 4]) == 0.0
    assert auroc([1, 1, 1], [1, 1]) == 0.5           # all tied -> chance


def test_metrics_match_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    a = np.round(rng.normal(1, 1, 500), 1)            # rounding creates ties
    b = np.round(rng.normal(0, 1, 300), 1)
    y = np.r_[np.ones(500), np.zeros(300)]
    s = np.r_[a, b]
    assert auroc(a, b) == pytest.approx(sk.roc_auc_score(y, s), abs=1e-12)
    assert average_precision(a, b) == pytest.approx(sk.average_precision_score(y, s), abs=1e-12)
    assert average_precision(-b, -a) == pytest.approx(sk.average_precision_score(1 - y, -s), abs=1e-12)


def test_fpr95_threshold_keeps_95_percent_of_id():
    rng = np.random.default_rng(1)
    a = rng.normal(size=10_000)
    thr = threshold_at_tpr(a, 0.95)
    assert (a >= thr).mean() >= 0.95
    assert (a >= thr).mean() < 0.951
    assert fpr_at_tpr(a, a + 100) == 1.0 and fpr_at_tpr(a, a - 100) == 0.0


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(2)
    a, b = rng.normal(1, 1, 400), rng.normal(0, 1, 400)
    lo, hi = bootstrap_ci(auroc, a, b, n_boot=200)
    assert lo < auroc(a, b) < hi
    m = evaluate(a, b, n_boot=50)
    assert {"auroc", "aupr_in", "aupr_out", "fpr95", "auroc_ci_low", "fpr95_ci_high"} <= set(m)


def test_msp_and_energy_definitions():
    z = np.array([[10.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    assert msp_score(z)[0] > msp_score(z)[1]
    assert np.allclose(msp_score(z)[1], 1 / 3)
    assert np.allclose(energy_score(z), np.log(np.exp(z).sum(1)))      # T * logsumexp(z / T), T = 1
    assert np.allclose(energy_score(z, 2.0), 2 * np.log(np.exp(z / 2).sum(1)))
    assert np.allclose(energy_score(z + 1000.0), energy_score(z) + 1000.0)  # numerically stable
    assert np.allclose(softmax(z).sum(1), 1)


def test_knn_matches_brute_force_and_ranks_outliers_lower():
    rng = np.random.default_rng(3)
    train = rng.normal(size=(300, 16)) + 3.0
    test = np.r_[rng.normal(size=(20, 16)) + 3.0, rng.normal(size=(20, 16)) - 3.0]
    knn = KNNScorer(k=5, block=7).fit(train)          # odd block size exercises the blocking
    s = knn.score(test)
    tn = train / np.linalg.norm(train, axis=1, keepdims=True)
    qn = test / np.linalg.norm(test, axis=1, keepdims=True)
    d = np.sqrt(np.maximum(((qn[:, None, :] - tn[None]) ** 2).sum(-1), 0))
    assert np.allclose(s, -np.sort(d, axis=1)[:, 4], atol=1e-5)
    assert auroc(s[:20], s[20:]) == 1.0
    many = knn.score_many_k(test, [1, 5])
    assert np.allclose(many[5], s) and (many[1] >= many[5]).all()


def test_mahalanobis_matches_direct_formula():
    rng = np.random.default_rng(4)
    K, d = 3, 5
    means = rng.normal(size=(K, d)) * 4
    y = rng.integers(0, K, 600)
    A = rng.normal(size=(d, d))
    f = means[y] + rng.normal(size=(600, d)) @ A
    m = MahalanobisScorer().fit(f, y, K)
    q = rng.normal(size=(10, d)) * 3
    P = np.linalg.inv(np.cov((f - m.means[y]).T, bias=True))
    direct = np.array([[(x - mu) @ P @ (x - mu) for mu in m.means] for x in q])
    assert np.allclose(m.distances(q), direct, rtol=1e-6, atol=1e-8)
    far = means[0] + 50 * A[0]
    assert m.score(far[None])[0] < m.score(means[0][None])[0]


def test_mahalanobis_requires_every_class():
    with pytest.raises(ValueError):
        MahalanobisScorer().fit(np.zeros((4, 2)), np.array([0, 0, 1, 1]), 3)
