
import numpy as np
from croptrust.thresholds import (
    select_threshold,
    certify_threshold,
    optimise_and_certify,
)

def test_select_threshold_maximises_coverage():
    scores = [0.99, 0.90, 0.80, 0.70, 0.60]
    correct = [1, 1, 1, 0, 0]
    result = select_threshold(scores, correct, 0.0)
    assert result["n_accepted"] == 3
    assert result["coverage"] == 0.6

def test_select_threshold_no_valid_predictions():
    result = select_threshold([0.9, 0.8], [0, 0], 0.0)
    assert result["n_accepted"] == 0

def test_certification_small_sample():
    result = certify_threshold(
        [0.9, 0.8, 0.7, 0.6],
        [1, 1, 1, 1],
        0.7, 0.01, 0.05
    )
    assert result["n_accepted"] == 3
    assert result["n_errors"] == 0
    assert result["risk_upper_bound"] > 0.01
    assert result["certified"] is False

def test_certification_bad_threshold():
    result = certify_threshold(
        [0.9, 0.8, 0.7, 0.6],
        [1, 0, 0, 0],
        0.6, 0.05
    )
    assert result["n_errors"] == 3
    assert result["certified"] is False

def test_optimise_and_certify():
    result = optimise_and_certify(
        [0.99, 0.95, 0.90, 0.50],
        [1, 1, 1, 0],
        [0.99, 0.95, 0.90, 0.50],
        [1, 1, 1, 0],
        0.05
    )
    assert result["threshold"] == 0.90
    assert result["selection_coverage"] == 0.75
