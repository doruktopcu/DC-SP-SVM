"""Feature groups by dynamic clustering with adaptive distances (Step 19), after Sabri et al. (2024).

Sabri, Verde, Balzanella, Maturo, Tairi, Yahyaouy and Riffi (2024, J. Classif. 41, 264-288; DC-KNN) split every a priori class
of the training objects into hidden subgroups by dynamic clustering (DC; Diday 1971): a representation step (one prototype
per cluster) alternates with an allocation step (every object to its nearest prototype). Their distances are adaptive (Diday
and Govaert 1977): every cluster has its own weights on the variables. Here the objects are the *features* (the columns of
the training fold), so the clusters are feature groups, i.e. SP-SVM stages.

Profile of a feature. Feature j is described by its similarity to every feature on the training rows,
    v_j = (|r_j1|, ..., |r_jp|, |phi_j1|, ..., |phi_jp|)  in [0, 1]^(2p),
with r the rank correlation of the values and phi the correlation of the missing-value indicators (auto_groups.profile_parts;
the "both" similarity of Step 15 is max(|r|, |phi|) of a pair, here the two are separate variables, diagonal of r = 1). The
adaptive weights of a group then show which variables define it: a group of columns from one data source shares its
missingness, a group of conservation scores its values.

Two modes.
  free (prior=None): DC with adaptive distances (Sabri et al. Sect. 3.1.2, Eqs. 5-6; weights as in their Eqs. 13-19),
      minimise  sum_k sum_{j in C_k} sum_d w_kd^beta (v_jd - z_kd)^2,  sum_d w_kd = 1;
      representation  z_k = mean profile of C_k (Eq. 3; the weights do not change the minimiser);
      weights         w_kd = 1 / sum_l (D_kd / D_kl)^(1/(beta-1)),  D_kd = sum_{j in C_k} (v_jd - z_kd)^2 + eps (Eq. 18);
      allocation      j -> argmin_k sum_d w_kd^beta (v_jd - z_kd)^2.
      n_groups, or group_size (at most that many features per group: ceil(p / group_size) groups, then auto_groups.cap_sizes),
      is user input.
  within families (prior = a priori groups of features, e.g. the hand-made families): the objective of Sabri et al. (Eq. 7):
      every family g is split into c_g hidden subgroups that are compact and far from the other families,
      minimise  sum_g sum_p sum_d w_gpd^beta sum_{j in C_gp} (v_jd - z_gpd)^2 / (n_g (z_gpd - zG_gd)^2);
      zG_g        the mean of the subgroup prototypes of all other families (Eq. 9 without its c_h factor: as printed, Eq. 9
                  gives c times that mean when the other family has c subgroups);
      prototype   Eq. 12, z_gpd = sum_j v_jd (v_jd - zG_gd) / sum_j (v_jd - zG_gd) = mean + var / (mean - zG) per variable;
                  centre="mean" uses the plain mean (ablation: Eq. 12 moves far outside [0, 1] when the mean is close to zG);
      weights     Eqs. 18-19 with D_gpd = sum_j (v_jd - z_gpd)^2 / (n_g (z_gpd - zG_gd)^2) + eps; w = 0 where z = zG (Eq. 19);
      allocation  Eq. 20 (n_g is the same for every subgroup of a family and cancels).
      c_g is n_sub: an integer, a list (one per family), or "silhouette": for c = 2..min(5, n_g - 1) the family is clustered
      in the free mode and the silhouette of its profiles (Euclidean) is computed; the best c is used, and the family stays
      whole (c_g = 1) when the best silhouette is below 0.25 ("no substantial structure", Kaufman and Rousseeuw 1990). Sabri
      et al. suggest the silhouette or the elbow to choose the number of subgroups. The stages are the subgroups, family by
      family in the given order. With a single family the mode falls back to the free mode inside it.
      objective="compact" drops the separation term: the free mode is run inside every family (adaptive DC per family).
      Why both: with the separation term the adaptive weights move to the variables that separate a family from the others
      (D_gpd falls with the gap, as a Fisher score), and all members of a family agree on those, so the criterion hardly
      depends on how the family is split (planted example in the unit tests, within_criterion: 0.00044 for the true split,
      0.00041 for a split that isolates one feature). The compact objective weights the variables on which a subgroup is
      compact and recovers planted subgroups.

Algorithm (both modes): random initial partition and uniform weights 1/m (Sabri et al. Algorithm 1, lines 5-6), then
iterations of allocation, representation and weighting until the partition no longer changes (at most max_iter). Deviations
from Algorithm 1 (listed in REPORT.md, Step 19):
  - batch allocation (all features of a family at once, families one after another) instead of one object at a time;
  - the loop stops when the partition no longer changes; the criterion of the within-family mode need not fall, because zG
    moves with the other families;
  - n_init random starts; the one with the smallest criterion is kept;
  - eps = 1e-3 times the mean dispersion of the profiles is added to every D, so a variable with zero spread in a small group
    cannot take all the weight (Eq. 19 gives it all the weight); in the free mode (and the compact objective), variables that
    are constant over the features being clustered are dropped for the same reason;
  - an empty cluster is re-seeded with the feature farthest from its own prototype.
beta is not reported by Sabri et al.; default 2 (w proportional to 1 / D). Everything is computed on the data passed in, so
inside SequentialProjectionSVM.fit it uses the training fold only.
"""
import math

import numpy as np
from sklearn.metrics import silhouette_score

from .auto_groups import cap_sizes, combine, merge_small, order_groups, profile_parts

SIL_MIN = 0.25  # Kaufman and Rousseeuw (1990): silhouette <= 0.25, no substantial structure
C_MAX = 5


def feature_profiles(X, min_overlap=50):
    """Profiles V (p x 2p: |rank correlation| with every column, then |missingness correlation|) and the Step 15 similarity S."""
    r, phi = profile_parts(X, min_overlap)
    S = combine(r, phi)
    r = r.copy()
    np.fill_diagonal(r, 1.0)
    return np.hstack([r, phi]), S


def adaptive_weights(D, beta):
    """Eq. 18: w_d = 1 / sum_l (D_d / D_l)^(1 / (beta - 1)) per row, so each row sums to 1; w = 0 where D is inf (Eq. 19,
    zero gap). D must be positive where finite."""
    if beta <= 1:
        raise ValueError("beta must be larger than 1")
    D = np.atleast_2d(np.asarray(D, dtype=float))
    with np.errstate(divide="ignore"):
        a = np.where(np.isfinite(D), D ** (-1.0 / (beta - 1.0)), 0.0)
    s = a.sum(axis=1, keepdims=True)
    return np.where(s > 0, a / np.where(s > 0, s, 1.0), 1.0 / D.shape[1])


def eq12_centre(V, zG):
    """Eq. 12 of Sabri et al.: z_d = sum_j v_jd (v_jd - zG_d) / sum_j (v_jd - zG_d); the plain mean where the denominator is 0."""
    V = np.atleast_2d(V)
    den = (V - zG).sum(axis=0)
    num = (V * (V - zG)).sum(axis=0)
    ok = np.abs(den) > 1e-12 * len(V)
    return np.where(ok, num / np.where(ok, den, 1.0), V.mean(axis=0))


def _random_labels(n, k, rng):
    """A random partition of n items into k non-empty clusters."""
    lab = np.concatenate([np.arange(k), rng.integers(0, k, n - k)])
    return rng.permutation(lab)


def _reseed(lab, cost, k):
    """Give every empty cluster the item that is farthest from its own prototype (from a cluster with more than one item)."""
    lab = lab.copy()
    for c in range(k):
        if (lab == c).any():
            continue
        own = cost[np.arange(len(lab)), lab]
        sizes = np.bincount(lab, minlength=k)
        movable = sizes[lab] > 1
        j = int(np.argmax(np.where(movable, own, -np.inf)))
        lab[j] = c
    return lab


def dc_free(V, k, beta=2.0, n_init=10, max_iter=100, rng=None, eps=None):
    """Free mode. Returns (labels, info) for the start with the smallest criterion. Variables that are constant over the
    features being clustered are dropped first: they carry no information, and with zero spread in every cluster they would
    take all the weight (weights of dropped variables are reported as 0)."""
    rng = np.random.default_rng(rng)
    n, m_all = V.shape
    keep = V.std(axis=0) > 1e-12
    if k <= 1 or n <= 1 or not keep.any():
        return np.zeros(n, int), {"criterion": 0.0, "trace": [0.0], "n_iter": 0, "weights": np.full((1, m_all), 1.0 / m_all)}
    if k >= n:
        return np.arange(n), {"criterion": 0.0, "trace": [0.0], "n_iter": 0, "weights": np.full((n, m_all), 1.0 / m_all)}
    V = V[:, keep]
    m = V.shape[1]
    if eps is None:
        eps = 1e-3 * float(((V - V.mean(axis=0)) ** 2).sum(axis=0).mean()) + 1e-12
    best = None
    for _ in range(n_init):
        lab = _random_labels(n, k, rng)
        Z = np.vstack([V[lab == c].mean(axis=0) for c in range(k)])
        W = np.full((k, m), 1.0 / m)
        trace = []
        for it in range(1, max_iter + 1):
            cost = (((V[:, None, :] - Z[None]) ** 2) * (W ** beta)[None]).sum(axis=2)
            new = _reseed(cost.argmin(axis=1), cost, k)
            moved = not np.array_equal(new, lab)
            lab = new
            Z = np.vstack([V[lab == c].mean(axis=0) for c in range(k)])
            D = np.vstack([((V[lab == c] - Z[c]) ** 2).sum(axis=0) for c in range(k)]) + eps
            W = adaptive_weights(D, beta)
            trace.append(float(((W ** beta) * D).sum()))
            if not moved and it > 1:
                break
        if best is None or trace[-1] < best[1]["criterion"] - 1e-12:
            Wf = np.zeros((k, m_all))
            Wf[:, keep] = W
            best = (lab, {"criterion": trace[-1], "trace": trace, "n_iter": it, "weights": Wf, "prototypes": Z,
                          "n_vars": int(keep.sum())})
    return best


def dc_within(V, prior, n_sub, beta=2.0, centre="eq12", n_init=10, max_iter=100, rng=None, eps=None):
    """Within-family mode (Sabri et al. Eqs. 7-20). prior: list of index arrays (the families); n_sub: subgroups per family.
    Returns (labels per family, info)."""
    if centre not in ("eq12", "mean"):
        raise ValueError("centre must be 'eq12' or 'mean'")
    rng = np.random.default_rng(rng)
    m = V.shape[1]
    fams = [np.asarray(f, int) for f in prior]
    G = len(fams)
    c = [min(int(n_sub[g]), len(fams[g])) for g in range(G)]
    if eps is None:
        eps = 1e-3 * float(((V - V.mean(axis=0)) ** 2).sum(axis=0).mean()) + 1e-12
    if G == 1:
        lab, info = dc_free(V[fams[0]], c[0], beta, n_init, max_iter, rng, eps)
        return [lab], {**info, "runaway": 0.0}

    def zG_of(Z, g):
        return np.vstack([Z[h] for h in range(G) if h != g]).mean(axis=0)

    def protos(Vg, lab, k, zG):
        means = np.vstack([Vg[lab == p].mean(axis=0) for p in range(k)])
        if centre == "mean":
            return means
        return np.vstack([eq12_centre(Vg[lab == p], zG) for p in range(k)])

    def disp(Vg, lab, k, Z, zG):
        """D_gpd of Eq. 13 (+ eps); inf where the gap is 0 (weight 0, Eq. 19)."""
        gap2 = (Z - zG) ** 2
        spread = np.vstack([((Vg[lab == p] - Z[p]) ** 2).sum(axis=0) for p in range(k)])
        with np.errstate(divide="ignore", invalid="ignore"):
            D = np.where(gap2 > 0, spread / (len(Vg) * np.where(gap2 > 0, gap2, 1.0)), np.inf)
        return D + eps

    best = None
    for _ in range(n_init):
        labs = [_random_labels(len(f), c[g], rng) for g, f in enumerate(fams)]
        Z = [np.vstack([V[f][labs[g] == p].mean(axis=0) for p in range(c[g])]) for g, f in enumerate(fams)]
        Z = [protos(V[f], labs[g], c[g], zG_of(Z, g)) for g, f in enumerate(fams)]
        W = [np.full((c[g], m), 1.0 / m) for g in range(G)]
        trace = []
        for it in range(1, max_iter + 1):
            moved = False
            for g, f in enumerate(fams):
                Vg, k = V[f], c[g]
                zG = zG_of(Z, g)
                if k > 1:
                    gap2 = (Z[g] - zG) ** 2
                    with np.errstate(divide="ignore", invalid="ignore"):
                        term = np.where(gap2[None] > 0, (Vg[:, None, :] - Z[g][None]) ** 2 / np.where(gap2 > 0, gap2, 1.0)[None], 0.0)
                    cost = (term * (W[g] ** beta)[None]).sum(axis=2)
                    new = _reseed(cost.argmin(axis=1), cost, k)
                    moved |= not np.array_equal(new, labs[g])
                    labs[g] = new
                Z[g] = protos(Vg, labs[g], k, zG)
                W[g] = adaptive_weights(disp(Vg, labs[g], k, Z[g], zG), beta)
            crit = 0.0
            for g, f in enumerate(fams):
                D = disp(V[f], labs[g], c[g], Z[g], zG_of(Z, g))
                crit += float(((W[g] ** beta) * np.where(np.isfinite(D), D, 0.0)).sum())
            trace.append(crit)
            if not moved and it > 1:
                break
        if best is None or trace[-1] < best[1]["criterion"] - 1e-12:
            runaway = max(float(np.abs(z).max()) for z in Z)  # profiles lie in [0, 1]
            best = ([l.copy() for l in labs], {"criterion": trace[-1], "trace": trace, "n_iter": it, "weights": [w.copy() for w in W],
                                               "prototypes": [z.copy() for z in Z], "runaway": runaway})
    return best


def within_criterion(V, prior, labs, beta=2.0, centre="eq12", iters=50, eps=None):
    """Criterion of Eq. 7 at a fixed split (labs: one label array per family): prototypes (Eq. 12 or mean, zG from the other
    families) and weights (Eq. 18) are iterated to a fixed point without moving any feature."""
    fams = [np.asarray(f, int) for f in prior]
    if eps is None:
        eps = 1e-3 * float(((V - V.mean(axis=0)) ** 2).sum(axis=0).mean()) + 1e-12
    ks = [int(l.max()) + 1 for l in labs]
    Z = [np.vstack([V[f][labs[g] == p].mean(axis=0) for p in range(ks[g])]) for g, f in enumerate(fams)]

    def zG_of(g):
        return np.vstack([Z[h] for h in range(len(fams)) if h != g]).mean(axis=0)

    for _ in range(iters):
        for g, f in enumerate(fams):
            zG = zG_of(g)
            Z[g] = np.vstack([(eq12_centre(V[f][labs[g] == p], zG) if centre == "eq12" else V[f][labs[g] == p].mean(axis=0))
                              for p in range(ks[g])])
    crit = 0.0
    for g, f in enumerate(fams):
        zG, Vg = zG_of(g), V[f]
        gap2 = (Z[g] - zG) ** 2
        spread = np.vstack([((Vg[labs[g] == p] - Z[g][p]) ** 2).sum(axis=0) for p in range(ks[g])])
        with np.errstate(divide="ignore", invalid="ignore"):
            D = np.where(gap2 > 0, spread / (len(Vg) * np.where(gap2 > 0, gap2, 1.0)), np.inf) + eps
        W = adaptive_weights(D, beta)
        crit += float(((W ** beta) * np.where(np.isfinite(D), D, 0.0)).sum())
    return crit


def choose_n_sub(Vf, beta=2.0, n_init=10, max_iter=100, rng=None, c_max=C_MAX):
    """Number of subgroups of one family by the silhouette of its profiles (free-mode DC for every candidate c); 1 if the best
    silhouette is below SIL_MIN. Returns (c, {c: silhouette})."""
    n = len(Vf)
    scores = {}
    for c in range(2, min(c_max, n - 1) + 1):
        lab, _ = dc_free(Vf, c, beta, n_init, max_iter, rng)
        if len(np.unique(lab)) > 1:
            scores[c] = float(silhouette_score(Vf, lab))
    if not scores:
        return 1, scores
    best = max(scores, key=lambda k: (scores[k], -k))
    return (best if scores[best] >= SIL_MIN else 1), scores


def dc_groups(X, y=None, n_groups=None, group_size=None, prior=None, n_sub=2, beta=2.0, centre="eq12", n_init=10,
              max_iter=100, min_size=1, order="strength", min_overlap=50, random_state=0, objective="separation",
              return_info=False):
    """Column-index lists (positions within X), one per group, in stage order; with return_info also a dict of diagnostics.
    objective (with prior): "separation" (Sabri et al. Eq. 7) or "compact" (the free mode inside every family, no separation
    term)."""
    if objective not in ("separation", "compact"):
        raise ValueError("objective must be 'separation' or 'compact'")
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    if p == 0:
        return ([], {}) if return_info else []
    rng = np.random.default_rng(random_state)
    V, S = feature_profiles(X, min_overlap)
    info = {"mode": "free" if prior is None else "within"}
    if prior is None:
        if group_size is not None:
            if group_size < 1:
                raise ValueError("group_size must be at least 1")
            n_groups = max(n_groups or 1, math.ceil(p / group_size))
        if n_groups is None:
            raise ValueError("the free mode needs n_groups or group_size")
        lab, dc = dc_free(V, min(n_groups, p), beta, n_init, max_iter, rng)
        clusters = [list(np.flatnonzero(lab == k)) for k in np.unique(lab)]
        if group_size is not None:
            clusters = cap_sizes(clusters, S, group_size)
        clusters = merge_small(clusters, S, min_size, p if group_size is None else group_size)
        groups = order_groups(clusters, X, y, order, min_overlap)
        info.update(dc, labels=lab)  # labels: cluster id of every column (the row of info["weights"])
    else:
        fams = [sorted(int(i) for i in f) for f in prior]
        flat = [i for f in fams for i in f]
        if sorted(flat) != list(range(p)):
            raise ValueError("prior must partition the columns")
        if n_sub == "silhouette":
            chosen = [choose_n_sub(V[f], beta, n_init, max_iter, rng) for f in fams]
            subs = [c for c, _ in chosen]
            info["silhouette"] = [s for _, s in chosen]
        else:
            subs = list(n_sub) if isinstance(n_sub, (list, tuple)) else [int(n_sub)] * len(fams)
        if objective == "separation":
            labs, dc = dc_within(V, fams, subs, beta, centre, n_init, max_iter, rng)
        else:
            res = [dc_free(V[f], min(c, len(f)), beta, n_init, max_iter, rng) for f, c in zip(fams, subs)]
            labs = [lab for lab, _ in res]
            dc = {"criterion": float(sum(r["criterion"] for _, r in res)), "n_iter": max(r["n_iter"] for _, r in res),
                  "weights": [r["weights"] for _, r in res]}
        info["objective"] = objective
        groups = []
        for f, lab in zip(fams, labs):
            sub = [[f[i] for i in np.flatnonzero(lab == k)] for k in np.unique(lab)]
            sub = merge_small(sub, S, min_size, p)
            groups += order_groups(sub, X, y, order, min_overlap)
        info.update(dc, n_sub=subs)
    info["profiles"] = V
    return (groups, info) if return_info else groups
