"""Phase 5: selective classification operating-threshold optimisation."""

from __future__ import annotations

import numpy as np
from scipy.stats import beta


def _validate(scores, correct):
    scores = np.asarray(scores, dtype=float).reshape(-1)
    correct = np.asarray(correct, dtype=bool).reshape(-1)

    if len(scores) == 0 or len(scores) != len(correct):
        raise ValueError("Scores and correctness must have equal, non-zero length.")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must contain only finite values.")

    return scores, correct


def select_threshold(scores, correct, target_risk):
    """Choose maximum-coverage threshold meeting empirical target risk.

    Predictions are accepted when score >= threshold.
    """
    scores, correct = _validate(scores, correct)

    if not 0 <= target_risk <= 1:
        raise ValueError("target_risk must be between 0 and 1.")

    candidates = np.unique(scores)
    candidates = np.sort(candidates)[::-1]

    best = {
        "threshold": float("inf"),
        "n_accepted": 0,
        "coverage": 0.0,
        "empirical_risk": None,
    }

    for threshold in candidates:
        accepted = scores >= threshold
        n = int(accepted.sum())
        errors = int((~correct[accepted]).sum())
        risk = errors / n

        if risk <= target_risk:
            if n > best["n_accepted"]:
                best = {
                    "threshold": float(threshold),
                    "n_accepted": n,
                    "coverage": float(n / len(scores)),
                    "empirical_risk": float(risk),
                }

    return best


def certify_threshold(scores, correct, threshold, target_risk, alpha=0.05):
    """Independently certify a fixed threshold using a one-sided
    Clopper-Pearson upper confidence bound.
    """
    scores, correct = _validate(scores, correct)

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    if not 0 <= target_risk <= 1:
        raise ValueError("target_risk must be between 0 and 1.")

    accepted = scores >= threshold
    n = int(accepted.sum())
    errors = int((~correct[accepted]).sum())

    if n == 0:
        empirical_risk = None
        upper_bound = 1.0
    else:
        empirical_risk = errors / n

        if errors == n:
            upper_bound = 1.0
        else:
            upper_bound = float(
                beta.ppf(1 - alpha, errors + 1, n - errors)
            )

    return {
        "n_accepted": n,
        "n_errors": errors,
        "coverage": float(n / len(scores)),
        "empirical_risk": (
            None if empirical_risk is None else float(empirical_risk)
        ),
        "risk_upper_bound": float(upper_bound),
        "alpha": float(alpha),
        "target_risk": float(target_risk),
        "certified": bool(upper_bound <= target_risk),
    }


def optimise_and_certify(
    selection_scores,
    selection_correct,
    certification_scores,
    certification_correct,
    target_risk,
    alpha=0.05,
):
    """Select on one independent set and certify once on another."""
    selected = select_threshold(
        selection_scores, selection_correct, target_risk
    )

    certified = certify_threshold(
        certification_scores,
        certification_correct,
        selected["threshold"],
        target_risk,
        alpha,
    )

    return {
        "threshold": selected["threshold"],
        "selection_coverage": selected["coverage"],
        "selection_empirical_risk": selected["empirical_risk"],
        "certification": certified,
    }
