"""Automatic feature groups for SP-SVM: cluster the columns that have no obvious family.

Two columns are similar when their values move together or when they are missing together:
    s_ij = max(|r_ij|, |phi_ij|)
  r_ij   rank (Spearman-type) correlation of the two columns on the rows where both are observed (0 if fewer than
         min_overlap such rows); columns are ranked first, then correlated pairwise, so missing values are not imputed;
  phi_ij correlation of the two missing-value indicators (0 when either column is never missing).
The missingness term puts the columns of one data source (all missing for the same variants) together even when their
values are only weakly related.
Clustering:
  n_groups given  spectral clustering of the similarity graph (normalised cut, sklearn SpectralClustering with
                  affinity="precomputed" and the deterministic "cluster_qr" assignment) into n_groups clusters;
  n_groups None   average-linkage hierarchical clustering on 1 - s, cut at similarity `threshold` (default 0.5), so the
                  number of groups is found from the data;
then clusters smaller than min_size are merged into the cluster they are most similar to (average similarity), so no
stage is built from a few weak columns.
Why spectral for a fixed number: cutting an average-linkage tree into a few clusters, or merging its clusters by average
similarity, does not work on annotation data. The last merges join rare, almost unrelated flags, so it gives one giant
cluster and a few single flags (checked on the 300 wide features: 249 of 300 columns in one of five groups). The
normalised cut balances the clusters. Everything is computed on the data passed in, so inside
SequentialProjectionSVM.fit it uses the training fold only.

Order of the groups (the stage order): "strength" (default) puts first the group whose strongest column has the largest
|rank correlation| with the label on the training data; "size" puts the largest first; "given" keeps cluster order.

Grouping study (Step 18) options:
  kind        which similarity: "both" (the default above), "values" (|r| only), "missing" (|phi| only), or "interaction"
              (supervised): a stage passes only two numbers on, so evidence that two columns carry only jointly (an
              interaction) is lost when they sit in different stages, while additive evidence survives in the stage score.
              "interaction" therefore links columns whose product explains what an additive model misses: a logistic model
              on all standardised, median-imputed columns plus missing indicators is fitted, and for every pair the score
              statistic of the product term z_i z_j is z_ij = |sum r z_i z_j| / sqrt(sum w z_i^2 z_j^2), with residuals
              r = y - p and weights w = p (1 - p) (no correction for the estimated coefficients, so a relative measure).
              s_ij = z_ij / max z (largest pair = 1). It needs y.
  group_size  the largest number of columns in a group (user input). Without n_groups, n_groups = ceil(p / group_size);
              after clustering, members of a group that is too large are moved, one at a time, to the group with room that
              they are most similar to (the move that costs the least average similarity), so every group has at most
              group_size columns. min_size merges never exceed group_size.
"""
import math

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import SpectralClustering
from sklearn.linear_model import LogisticRegression

KINDS = ("both", "values", "missing", "interaction")


def similarity(X, min_overlap=50, kind="both", y=None):
    """Similarity of the columns of X, symmetric, in [0, 1], diagonal 1. kind="both": max(|rank correlation of values|,
    |correlation of missing indicators|); "values" or "missing": one of the two; "interaction": see the module docstring."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    X = np.asarray(X, dtype=float)
    if kind == "interaction":
        if y is None:
            raise ValueError("kind='interaction' needs y")
        return interaction_similarity(X, y)
    r, phi = profile_parts(X, min_overlap, values=kind in ("both", "values"), missing=kind in ("both", "missing"))
    return combine(r, phi)


def profile_parts(X, min_overlap=50, values=True, missing=True):
    """The two parts of the similarity, p x p each (zeros for a part not asked for): |rank correlation| of the values on the rows
    where both columns are observed (0 below min_overlap rows) and |correlation| of the missing-value indicators (0 for a column
    that is never missing)."""
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    r = np.zeros((p, p))
    if values:
        r = pd.DataFrame(X).rank().corr(min_periods=min_overlap).abs().fillna(0.0).to_numpy()
    phi = np.zeros((p, p))
    if missing:
        M = np.isnan(X).astype(float)
        has = M.std(axis=0) > 0
        if has.sum() > 1:
            phi[np.ix_(has, has)] = np.abs(np.nan_to_num(np.corrcoef(M[:, has], rowvar=False)))
    return r, phi


def combine(r, phi):
    """s_ij = max(|r_ij|, |phi_ij|), symmetric, diagonal 1, in [0, 1]."""
    s = np.maximum(r, phi)
    s = (s + s.T) / 2
    np.fill_diagonal(s, 1.0)
    return np.clip(s, 0.0, 1.0)


def interaction_similarity(X, y):
    """Pairwise interaction strength against an additive logistic model (module docstring), scaled to [0, 1]."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    M = np.isnan(X)
    med = np.nan_to_num(np.nanmedian(np.where(M.all(axis=0), 0.0, X), axis=0))
    Xi = np.where(M, med, X)
    sd = Xi.std(axis=0)
    Z = (Xi - Xi.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    ind = M[:, M.any(axis=0) & ~M.all(axis=0)].astype(float)
    base = np.hstack([Z, ind])
    prob = LogisticRegression(max_iter=2000).fit(base, y).predict_proba(base)[:, 1]
    r, w = y - prob, prob * (1 - prob)
    U = Z.T @ (Z * r[:, None])
    Z2 = Z ** 2
    V = Z2.T @ (Z2 * w[:, None])
    z = np.abs(U) / np.sqrt(np.maximum(V, 1e-12))
    np.fill_diagonal(z, 0.0)
    top = z.max()
    s = z / top if top > 0 else z
    s = (s + s.T) / 2
    np.fill_diagonal(s, 1.0)
    return np.clip(s, 0.0, 1.0)


def _mean_sim(S, m, members):
    return float(S[m, members].mean()) if len(members) else 0.0


def cap_sizes(clusters, S, cap):
    """Move columns out of groups larger than cap, one at a time, to the group with room they are most similar to."""
    clusters = [list(c) for c in clusters]
    p = sum(len(c) for c in clusters)
    while len(clusters) * cap < p:
        clusters.append([])
    while True:
        big = [i for i, c in enumerate(clusters) if len(c) > cap]
        if not big:
            return [c for c in clusters if c]
        i = max(big, key=lambda k: len(clusters[k]))
        src = clusters[i]
        room = [k for k, c in enumerate(clusters) if k != i and len(c) < cap]
        best = max((_mean_sim(S, m, clusters[k]) - _mean_sim(S, m, [x for x in src if x != m]), -m, k)
                   for m in src for k in room)
        m, k = -best[1], best[2]
        src.remove(m)
        clusters[k].append(m)


def label_strength(X, y, min_overlap=50):
    """|rank correlation| of every column with y, on the rows where the column is observed."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        ok = ~np.isnan(X[:, j])
        if ok.sum() >= min_overlap and np.nanstd(X[ok, j]) > 0:
            out[j] = abs(pd.Series(X[ok, j]).rank().corr(pd.Series(y[ok]).rank()))
    return np.nan_to_num(out)


def correlation_groups(X, y=None, n_groups=None, threshold=0.5, min_size=3, order="strength", min_overlap=50, kind="both",
                       group_size=None):
    """Column-index lists (positions within X), one per group, in stage order."""
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    if p == 0:
        return []
    if p == 1:
        return [[0]]
    if group_size is not None:
        if group_size < 1:
            raise ValueError("group_size must be at least 1")
        n_groups = max(n_groups or 1, math.ceil(p / group_size))
    S = similarity(X, min_overlap, kind=kind, y=y)
    if n_groups is not None and n_groups >= p:
        lab = np.arange(p)
    elif n_groups is not None:
        lab = SpectralClustering(n_clusters=max(1, n_groups), affinity="precomputed", assign_labels="cluster_qr",
                                 random_state=0).fit_predict(S) if n_groups > 1 else np.zeros(p, int)
    else:
        Z = linkage(squareform(1.0 - S, checks=False), method="average")
        lab = fcluster(Z, t=1.0 - threshold, criterion="distance")
    clusters = [list(np.flatnonzero(lab == c)) for c in np.unique(lab)]
    if group_size is not None:
        clusters = cap_sizes(clusters, S, group_size)
    clusters = merge_small(clusters, S, min_size, p if group_size is None else group_size)
    return order_groups(clusters, X, y, order, min_overlap)


def merge_small(clusters, S, min_size, cap):
    """Merge clusters below min_size into their most similar cluster (average similarity), smallest first, only into a cluster
    that stays within cap columns (a small cluster with no such partner is kept). Members sorted."""
    clusters = [list(c) for c in clusters]
    kept = []
    while len(clusters) > 1:
        sizes = [len(c) for c in clusters]
        small = int(np.argmin(sizes))
        if sizes[small] >= min_size:
            break
        a = clusters.pop(small)
        ok = [k for k, b in enumerate(clusters) if len(b) + len(a) <= cap]
        if not ok:
            kept.append(a)
            continue
        sims = [S[np.ix_(a, clusters[k])].mean() for k in ok]
        clusters[ok[int(np.argmax(sims))]] += a
    return [sorted(c) for c in clusters + kept]


def order_groups(clusters, X, y, order="strength", min_overlap=50):
    """Stage order: "strength" (largest |rank correlation| of a member with y first; needs y), "size" (largest first) or
    "given"."""
    clusters = list(clusters)
    if order == "strength" and y is not None:
        st = label_strength(X, y, min_overlap)
        clusters.sort(key=lambda c: (-st[c].max(), -len(c)))
    elif order == "size":
        clusters.sort(key=lambda c: -len(c))
    return clusters
