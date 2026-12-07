"""Phase 4 (PHASE4_HANDOFF.md 4.3): selective classification from a confidence score.

Sort predictions from most to least confident. Accepting only the top fraction c ("coverage")
gives a selective risk r(c) = error rate among the accepted predictions. Sweeping c from 1/n
to 1 gives the risk-coverage curve (Geifman & El-Yaniv 2017).

- AURC    area under the risk-coverage curve, here the mean of r over the n coverage points
          (lower is better).
- E-AURC  AURC minus the AURC of an oracle that ranks every correct prediction above every
          wrong one; removes the part of AURC that is due to the error rate itself, so models
          with different accuracy can be compared on ranking quality alone.
- accuracy at a fixed coverage, and the largest coverage whose selective risk stays below a
  target (for example 1%).

Ties in the score are broken by a stable sort, so the result is deterministic.
"""
from __future__ import annotations

import math

import numpy as np


def risk_coverage(confidence, correct):
    conf = np.asarray(confidence, float)
    c = np.asarray(correct, float)
    order = np.argsort(-conf, kind="mergesort")
    hits = np.cumsum(c[order])
    n = len(c)
    k = np.arange(1, n + 1)
    return k / n, 1.0 - hits / k


def aurc(confidence, correct) -> float:
    _, risk = risk_coverage(confidence, correct)
    return float(risk.mean())


def oracle_aurc(correct) -> float:
    c = np.asarray(correct, float)
    return aurc(c, c)  # every correct prediction ranked first


def eaurc(confidence, correct) -> float:
    return aurc(confidence, correct) - oracle_aurc(correct)


def accuracy_at_coverage(confidence, correct, coverage: float) -> float:
    conf = np.asarray(confidence, float)
    k = max(1, int(math.ceil(coverage * len(conf))))
    idx = np.argsort(-conf, kind="mergesort")[:k]
    return float(np.asarray(correct, float)[idx].mean())


def coverage_at_risk(confidence, correct, max_risk: float) -> float:
    """Largest coverage whose selective risk is <= max_risk (0 if none)."""
    cov, risk = risk_coverage(confidence, correct)
    ok = np.flatnonzero(risk <= max_risk + 1e-12)
    return float(cov[ok.max()]) if len(ok) else 0.0


def selective_metrics(confidence, correct, coverages=(0.8, 0.9, 0.95), risks=(0.01, 0.005)) -> dict:
    out = {"n": int(len(correct)), "accuracy": float(np.mean(correct)),
           "aurc": aurc(confidence, correct), "eaurc": eaurc(confidence, correct)}
    for c in coverages:
        out[f"acc@{int(round(c * 100))}%cov"] = accuracy_at_coverage(confidence, correct, c)
    for r in risks:
        out[f"cov@{r * 100:g}%risk"] = coverage_at_risk(confidence, correct, r)
    return out
