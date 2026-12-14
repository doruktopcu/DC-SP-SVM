"""Decision thresholds for balanced accuracy, chosen from training data only (Step 17).

A score s is turned into a label by s > t. The default threshold is t = 0 (the predict() of an SVM or a logistic model).
Two rules choose t from out-of-fold scores of the training fold (scores of variants that the model scoring them did not see):
  prior_threshold    a Platt sigmoid p = 1 / (1 + exp(-(a s + b))) is fitted to the training scores, and t is the score where
                     p equals the training share of positives pi. For calibrated probabilities p > pi is the rule that
                     maximises balanced accuracy (expected TPR + TNR), so this is the textbook threshold for that metric.
  ba_max_threshold   the threshold with the highest balanced accuracy on the training scores (empirical, no model).
The same ba_max_threshold applied to the test scores is an oracle: it is not an estimate of performance, only an upper bound
of what any threshold could reach with those scores.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression


def predict_at(score, t):
    return (np.asarray(score) > t).astype(int)


def ba_max_threshold(y, score):
    """Threshold t maximising balanced accuracy of score > t on (y, score); the midpoint between two neighbouring distinct
    scores. Ties in balanced accuracy go to the highest threshold."""
    y, s = np.asarray(y).astype(int), np.asarray(score, dtype=float)
    P, N = y.sum(), len(y) - y.sum()
    if P == 0 or N == 0:
        raise ValueError("both classes are needed")
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]  # last index of each run of equal scores
    tp, fp = np.cumsum(y)[last], np.cumsum(1 - y)[last]
    ba = np.r_[0.5, (tp / P + 1 - fp / N) / 2]  # first entry: nothing predicted positive
    i = int(np.argmax(ba))
    if i == 0:
        return float(s[0])
    j = last[i - 1]
    return float((s[j] + s[j + 1]) / 2) if j + 1 < len(s) else float(s[j] - 1.0)


def platt(y, score):
    """Slope a and intercept b of an (effectively) unpenalised logistic fit of y on the score (C = 1e10, which works the same
    in scikit-learn 1.6 and 1.8)."""
    lr = LogisticRegression(C=1e10, max_iter=1000).fit(np.asarray(score, dtype=float).reshape(-1, 1), np.asarray(y).astype(int))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def prior_threshold(y, score, prior=None):
    """Score at which the Platt probability equals the prior (default: the share of positives in y)."""
    pi = float(np.mean(y)) if prior is None else float(prior)
    a, b = platt(y, score)
    if a <= 0:
        raise ValueError("the scores do not increase with the positive class")
    return (np.log(pi / (1 - pi)) - b) / a
