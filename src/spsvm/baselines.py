"""Baseline pipelines (CLAUDE.md Section 4).

Every pipeline imputes (median, with missing indicators) and standardises inside the
training fold. The projection baselines reduce to d dimensions and then fit an RBF-SVM,
so they can be compared with SP-SVM at the same dimension.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC


class PLSProjection(BaseEstimator, TransformerMixin):
    """PLS x-scores as a transformer (PLSRegression alone returns a tuple inside a pipeline)."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        self.pls_ = PLSRegression(self.n_components).fit(X, y)
        return self

    def transform(self, X):
        return self.pls_.transform(X)


class OneShotSVMProjection(BaseEstimator, TransformerMixin):
    """d mutually orthogonal linear-SVM directions on all features at once (pilot's ortho_dirs)."""

    def __init__(self, d=2, C=1.0):
        self.d = d
        self.C = C

    def fit(self, X, y):
        W, R = [], np.asarray(X, dtype=float).copy()
        for _ in range(self.d):
            w = LinearSVC(C=self.C, dual=False, max_iter=5000).fit(R, y).coef_.ravel()
            w = w / (np.linalg.norm(w) + 1e-12)
            W.append(w)
            R = R - np.outer(R @ w, w)
        self.W_ = np.array(W).T
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) @ self.W_


def _prep():
    return [SimpleImputer(strategy="median", add_indicator=True), StandardScaler()]


def _rbf():
    return SVC(kernel="rbf", C=1.0, gamma="scale")


# name -> (factory, output dimension used by the classifier; None = all features)
FULL_DIM = {
    "logistic_regression": (lambda: make_pipeline(*_prep(), LogisticRegression(max_iter=2000)), None),
    "linear_svm": (lambda: make_pipeline(*_prep(), LinearSVC(C=1.0, dual=False, max_iter=5000)), None),
    "rbf_svm": (lambda: make_pipeline(*_prep(), _rbf()), None),
    "gaussian_nb": (lambda: make_pipeline(*_prep(), GaussianNB()), None),
}
LOW_DIM = {
    "pca2_rbf": (lambda: make_pipeline(*_prep(), PCA(2), StandardScaler(), _rbf()), 2),
    "pls2_rbf": (lambda: make_pipeline(*_prep(), PLSProjection(2), StandardScaler(), _rbf()), 2),
    "lda1_rbf": (lambda: make_pipeline(*_prep(), LinearDiscriminantAnalysis(n_components=1), _rbf()), 1),
    "oneshot2_rbf": (lambda: make_pipeline(*_prep(), OneShotSVMProjection(2), StandardScaler(), _rbf()), 2),
    "pca3_rbf": (lambda: make_pipeline(*_prep(), PCA(3), StandardScaler(), _rbf()), 3),
    "pls3_rbf": (lambda: make_pipeline(*_prep(), PLSProjection(3), StandardScaler(), _rbf()), 3),
}


def scores(model, X):
    """Continuous score for ROC-AUC: decision function where available, else P(y = 1)."""
    if hasattr(model, "decision_function"):
        try:
            return model.decision_function(X)
        except AttributeError:
            pass
    return model.predict_proba(X)[:, 1]
