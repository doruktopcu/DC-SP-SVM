"""Unit tests for the training-only decision thresholds (src/spsvm/thresholds.py)."""
import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score

from spsvm.thresholds import ba_max_threshold, platt, predict_at, prior_threshold


def brute_force_best(y, s):
    cands = np.r_[np.unique(s) - 1e-9, np.unique(s).max() + 1]
    return max(balanced_accuracy_score(y, predict_at(s, t)) for t in cands)


@pytest.mark.parametrize("seed", range(5))
def test_ba_max_threshold_reaches_the_best_balanced_accuracy(seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(300) < 0.3).astype(int)
    s = rng.normal(size=300) + 1.2 * y
    t = ba_max_threshold(y, s)
    assert balanced_accuracy_score(y, predict_at(s, t)) == pytest.approx(brute_force_best(y, s))


def test_ba_max_threshold_with_ties_and_separable_data():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([-1.0, -1.0, 0.5, 2.0, 2.0])
    t = ba_max_threshold(y, s)
    assert 0.5 < t < 2.0
    assert balanced_accuracy_score(y, predict_at(s, t)) == 1.0


def test_ba_max_threshold_needs_both_classes():
    with pytest.raises(ValueError):
        ba_max_threshold(np.ones(4), np.arange(4.0))


def test_platt_recovers_a_known_sigmoid():
    rng = np.random.default_rng(0)
    s = rng.normal(size=20_000) * 2
    y = (rng.random(20_000) < 1 / (1 + np.exp(-(1.5 * s - 0.7)))).astype(int)
    a, b = platt(y, s)
    assert a == pytest.approx(1.5, abs=0.1) and b == pytest.approx(-0.7, abs=0.1)


def test_prior_threshold_is_where_the_probability_equals_the_prior():
    rng = np.random.default_rng(1)
    s = rng.normal(size=20_000) * 2
    y = (rng.random(20_000) < 1 / (1 + np.exp(-(s - 1.0)))).astype(int)
    t = prior_threshold(y, s)
    a, b = platt(y, s)
    assert 1 / (1 + np.exp(-(a * t + b))) == pytest.approx(y.mean())
    assert prior_threshold(y, s, prior=0.5) == pytest.approx(-b / a)


def test_prior_threshold_beats_the_default_on_imbalanced_calibrated_scores():
    # calibrated log-odds of a 20% prevalence problem: the default threshold (0) predicts too few positives
    rng = np.random.default_rng(2)
    y = (rng.random(20_000) < 0.2).astype(int)
    x = rng.normal(size=20_000) + 1.5 * y
    logit = 1.5 * x - 1.125 + np.log(0.2 / 0.8)
    t = prior_threshold(y, logit)
    assert t < 0
    assert balanced_accuracy_score(y, predict_at(logit, t)) > balanced_accuracy_score(y, predict_at(logit, 0.0)) + 0.02
