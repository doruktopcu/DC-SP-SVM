"""Unit tests for feature groups by dynamic clustering with adaptive distances (src/spsvm/dc_groups.py, Step 19)."""
import numpy as np
import pytest

from spsvm.dc_groups import adaptive_weights, choose_n_sub, dc_free, dc_groups, eq12_centre, feature_profiles
from spsvm.estimator import SequentialProjectionSVM


def planted(n=600, seed=0):
    """Three blocks of columns: block 0 and block 1 are two latent factors (values move together); block 2 is one data
    source whose columns are missing together for 40% of the rows and whose values are only weakly related."""
    rng = np.random.default_rng(seed)
    f0, f1 = rng.normal(size=n), rng.normal(size=n)
    cols, truth = [], []
    for _ in range(4):
        cols.append(f0 + 0.3 * rng.normal(size=n)); truth.append(0)
    for _ in range(3):
        cols.append(f1 + 0.3 * rng.normal(size=n)); truth.append(1)
    miss = rng.random(n) < 0.4
    weak = rng.normal(size=n)
    for _ in range(4):
        c = 0.3 * weak + rng.normal(size=n)
        c[miss] = np.nan
        cols.append(c); truth.append(2)
    X = np.column_stack(cols)
    y = (f0 + 0.5 * f1 + 0.5 * rng.normal(size=n) > 0).astype(int)
    return X, y, np.array(truth)


def as_labels(groups, p):
    lab = np.empty(p, int)
    for k, g in enumerate(groups):
        lab[list(g)] = k
    return lab


def same_partition(a, b):
    return all((a[i] == a[j]) == (b[i] == b[j]) for i in range(len(a)) for j in range(len(a)))


def test_eq12_is_the_closed_form_and_the_minimiser():
    rng = np.random.default_rng(1)
    v = rng.uniform(0.2, 0.8, size=(7, 3))
    zG = np.array([0.05, 0.95, 0.1])
    z = eq12_centre(v, zG)
    mean, var = v.mean(axis=0), v.var(axis=0)
    assert np.allclose(z, mean + var / (mean - zG))
    for d in range(3):  # Eq. 12 minimises sum_j (v_j - z)^2 / (z - zG)^2 (on the side of zG away from the data)
        grid = np.linspace(mean[d] - 0.3, mean[d] + 0.3, 60001) if zG[d] < mean[d] else np.linspace(mean[d] - 0.3, mean[d] + 0.3, 60001)
        grid = grid[np.abs(grid - zG[d]) > 1e-3]
        obj = ((v[:, d][:, None] - grid[None]) ** 2).sum(axis=0) / (grid - zG[d]) ** 2
        assert abs(grid[np.argmin(obj)] - z[d]) < 1e-3


def test_eq12_runs_outside_the_data_when_the_mean_is_close_to_zG():
    v = np.array([[0.4], [0.6]])
    z = eq12_centre(v, np.array([0.49]))
    assert np.isclose(z[0], 0.5 + 0.01 / 0.01)  # 1.5, outside [0.4, 0.6]


def test_adaptive_weights_sum_to_one_and_follow_D():
    D = np.array([[1.0, 2.0, 4.0], [0.5, np.inf, 0.5]])
    for beta in (1.5, 2.0, 4.0):
        w = adaptive_weights(D, beta)
        assert np.allclose(w.sum(axis=1), 1.0)
        assert np.allclose(w[0] / w[0, 0], (D[0] / D[0, 0]) ** (-1 / (beta - 1)))
        assert w[1, 1] == 0.0  # zero gap (D = inf): weight 0, Eq. 19
    assert np.allclose(adaptive_weights(D, 2.0)[0], np.array([4, 2, 1]) / 7)
    with pytest.raises(ValueError):
        adaptive_weights(D, 1.0)


def test_profiles_have_value_and_missingness_parts():
    X, _, truth = planted()
    V, S = feature_profiles(X)
    p = X.shape[1]
    assert V.shape == (p, 2 * p)
    assert np.allclose(np.diag(V[:, :p]), 1.0)
    assert np.allclose(V[:7, p:], 0.0)  # columns that are never missing have no missingness profile
    assert (V[7:, p + 7:] > 0.99).all()  # the missing-together block
    assert np.allclose(S, S.T) and np.allclose(np.diag(S), 1.0)


@pytest.mark.parametrize("beta", [2.0, 4.0])
def test_free_mode_recovers_planted_blocks(beta):
    X, y, truth = planted()
    g = dc_groups(X, y, n_groups=3, beta=beta)
    assert same_partition(as_labels(g, X.shape[1]), truth)


def test_free_mode_criterion_never_increases():
    X, _, _ = planted()
    V, _ = feature_profiles(X)
    for seed in range(5):
        _, info = dc_free(V, 3, beta=2.0, n_init=1, rng=seed)
        t = info["trace"]
        assert all(b <= a + 1e-9 for a, b in zip(t, t[1:]))


def test_every_column_once_and_size_cap():
    X, y, _ = planted()
    p = X.shape[1]
    for s in range(1, p + 1):
        g = dc_groups(X, y, group_size=s)
        assert sorted(c for grp in g for c in grp) == list(range(p))
        assert max(len(grp) for grp in g) <= s


def test_compact_within_mode_finds_hidden_subgroups_of_a_family():
    X, y, truth = planted()
    prior = [list(range(7)), list(range(7, 11))]  # family 1 = blocks 0 and 1 together; family 2 = block 2
    g, info = dc_groups(X, y, prior=prior, n_sub=[2, 1], objective="compact", return_info=True)
    assert same_partition(as_labels(g, X.shape[1]), truth)
    assert info["n_sub"] == [2, 1]


def test_separation_mode_keeps_subgroups_inside_their_family():
    X, y, _ = planted()
    prior = [list(range(7)), list(range(7, 11))]
    g, info = dc_groups(X, y, prior=prior, n_sub=[2, 2], return_info=True)
    assert len(g) == 4 and info["objective"] == "separation"
    assert all(set(grp) <= set(prior[0]) or set(grp) <= set(prior[1]) for grp in g)
    assert sorted(c for grp in g for c in grp) == list(range(X.shape[1]))
    assert np.isfinite(info["criterion"]) and info["runaway"] > 0


def test_separation_criterion_cannot_tell_the_true_split_from_a_singleton():
    """Why the compact objective exists: Eq. 7's weights go to the variables that separate the family from the others, which all
    members share, so the true split and a split isolating one feature cost almost the same."""
    from spsvm.dc_groups import within_criterion
    X, _, _ = planted()
    V, _ = feature_profiles(X)
    fams = [np.arange(7), np.arange(7, 11)]
    other = np.zeros(4, int)
    true = within_criterion(V, fams, [np.array([0, 0, 0, 0, 1, 1, 1]), other])
    single = within_criterion(V, fams, [np.array([0, 1, 0, 0, 0, 0, 0]), other])
    assert single <= 1.05 * true  # Eq. 7 does not prefer the true split (it is 7% higher here)
    # without the separation term (free mode inside the family, constant variables dropped) the true split is clearly better
    from spsvm.dc_groups import adaptive_weights
    Vf = V[:7][:, V[:7].std(axis=0) > 1e-12]
    eps = 1e-3 * float(((Vf - Vf.mean(axis=0)) ** 2).sum(axis=0).mean())
    def compact(lab, beta=2.0):
        D = np.vstack([((Vf[lab == p] - Vf[lab == p].mean(axis=0)) ** 2).sum(axis=0) for p in range(2)]) + eps
        return float((adaptive_weights(D, beta) ** beta * D).sum())
    assert compact(np.array([0, 0, 0, 0, 1, 1, 1])) < 0.6 * compact(np.array([0, 1, 0, 0, 0, 0, 0]))


def test_silhouette_splits_a_mixed_family_and_keeps_a_plain_one_whole():
    X, _, truth = planted()
    V, _ = feature_profiles(X)
    c_mixed, s_mixed = choose_n_sub(V[:7], rng=0)
    assert c_mixed == 2 and s_mixed[2] >= 0.25
    rng = np.random.default_rng(3)
    f = rng.normal(size=600)
    plain = np.column_stack([f + rng.normal(size=600) for _ in range(6)])  # one factor: no subgroups
    Vp, _ = feature_profiles(plain)
    c_plain, s_plain = choose_n_sub(Vp, rng=0)
    assert c_plain == 1 and max(s_plain.values()) < 0.25


def test_prior_must_partition_the_columns_and_free_mode_needs_a_size():
    X, y, _ = planted()
    with pytest.raises(ValueError):
        dc_groups(X, y, prior=[[0, 1, 2], [3, 4]])
    with pytest.raises(ValueError):
        dc_groups(X, y)


def test_deterministic_for_a_seed():
    X, y, _ = planted()
    a = dc_groups(X, y, n_groups=3, random_state=5)
    b = dc_groups(X, y, n_groups=3, random_state=5)
    assert a == b


def test_estimator_dc_option_uses_training_rows_only():
    X, y, truth = planted()
    tr = np.arange(400)
    m = SequentialProjectionSVM([], auto_group={"method": "dc", "n_groups": 3}, final="logreg", cv=3).fit(X[tr], y[tr])
    assert m.groups_ == dc_groups(X[tr], y[tr], n_groups=3)
    assert sorted(c for g in m.groups_ for c in g) == list(range(X.shape[1]))
    assert m.predict(X[400:]).shape == (200,)
    assert "criterion" in m.auto_info_ and "profiles" not in m.auto_info_


def test_estimator_dc_prior_uses_column_indices_of_X():
    X, y, truth = planted()
    prior = [list(range(7)), list(range(7, 11))]
    m = SequentialProjectionSVM([], auto_group={"method": "dc", "prior": prior, "n_sub": [2, 1], "objective": "compact"},
                                final="logreg", cv=3).fit(X, y)
    assert same_partition(as_labels(m.groups_, X.shape[1]), truth)
    m2 = SequentialProjectionSVM([[0, 1]], auto_group={"method": "dc", "prior": [list(range(2, 7)), list(range(7, 11))], "n_sub": 1},
                                 final="logreg", cv=3).fit(X, y)
    assert m2.groups_ == [[0, 1], list(range(2, 7)), list(range(7, 11))]  # fixed group first, then the automatic ones


def test_unknown_method_is_refused():
    X, y, _ = planted()
    with pytest.raises(ValueError):
        SequentialProjectionSVM([], auto_group={"method": "kmeans", "n_groups": 2}, final="logreg", cv=3).fit(X, y)
