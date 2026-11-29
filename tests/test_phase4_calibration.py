"""Phase 4 unit tests on synthetic arrays (no images, no torch, no real dataset statistics)."""
import numpy as np
import pytest

from croptrust.calibration import calibration_metrics, ece, fit_temperature, nll
from croptrust.conformal import (aps_scores, aps_sets, calibrate, conformal_quantile, lac_sets,
                                 predict_sets, set_metrics)
from croptrust.calibration import softmax


def _synthetic(n, K=10, true_T=1.0, seed=0):
    """Labels drawn from softmax(z / true_T): then the correctly-calibrated temperature is true_T."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, K)) * 3
    p = softmax(z, true_T)
    y = np.array([rng.choice(K, p=row) for row in p])
    return z, y


def test_temperature_recovers_known_value():
    z, y = _synthetic(20_000, true_T=2.5)
    T = fit_temperature(z, y)
    assert T == pytest.approx(2.5, rel=0.05)
    assert nll(z, y, T) < nll(z, y, 1.0)
    for t in (T * 0.9, T * 1.1):                     # it is the minimum
        assert nll(z, y, T) <= nll(z, y, t)


def test_temperature_scaling_reduces_ece_and_keeps_accuracy():
    z, y = _synthetic(20_000, true_T=3.0, seed=1)
    T = fit_temperature(z[:10_000], y[:10_000])
    before = calibration_metrics(z[10_000:], y[10_000:], 1.0)
    after = calibration_metrics(z[10_000:], y[10_000:], T)
    assert after["accuracy"] == before["accuracy"]
    assert after["ece_15_width"] < before["ece_15_width"]
    assert after["nll"] < before["nll"]


def test_ece_perfect_and_worst():
    p = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert ece(p, np.array([0, 1])) == 0.0
    assert ece(p, np.array([1, 0])) == 1.0


def test_conformal_quantile_finite_sample():
    s = np.arange(1, 20)                              # n = 19
    assert conformal_quantile(s, 0.1) == 18           # ceil(20 * 0.9) = 18th smallest
    assert conformal_quantile(s, 0.01) == float("inf")   # ceil(20 * 0.99) = 20 > n


@pytest.mark.parametrize("method", ["lac", "aps"])
@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
def test_split_conformal_coverage_on_exchangeable_data(method, alpha):
    z, y = _synthetic(40_000, K=8, true_T=1.0, seed=2)
    p = softmax(z)
    q = calibrate(method, p[:20_000], y[:20_000], alpha)
    m = set_metrics(predict_sets(method, p[20_000:], q), y[20_000:])
    # guarantee: >= 1 - alpha in expectation; with 20k points the slack is well below 0.01
    assert m["coverage"] >= 1 - alpha - 0.01
    assert m["coverage"] <= 1 - alpha + 0.02         # and not trivially (split CP is tight)


def test_sets_contain_true_label_iff_score_below_qhat():
    rng = np.random.default_rng(3)
    p = softmax(rng.normal(size=(200, 6)) * 2)
    y = rng.integers(0, 6, 200)
    q = 0.7
    assert np.array_equal(lac_sets(p, q)[np.arange(200), y], (1 - p[np.arange(200), y]) <= q)
    s_aps = aps_scores(p, y, randomised=False)
    assert np.array_equal(aps_sets(p, q, randomised=False)[np.arange(200), y], s_aps <= q)


def test_aps_nonrandom_sets_are_top_k_prefixes():
    rng = np.random.default_rng(4)
    p = softmax(rng.normal(size=(100, 7)) * 2)
    sets = aps_sets(p, 0.8, randomised=False)
    order = np.argsort(-p, axis=1)
    for row, o in zip(sets, order):
        k = row.sum()
        assert row[o[:k]].all() and not row[o[k:]].any()


def test_set_metrics_fields():
    sets = np.array([[True, False], [True, True], [False, False]])
    m = set_metrics(sets, np.array([0, 1, 0]))
    assert m["coverage"] == pytest.approx(2 / 3)
    assert m["frac_empty"] == pytest.approx(1 / 3) and m["frac_singleton"] == pytest.approx(1 / 3)
    assert "coverage" not in set_metrics(sets)
