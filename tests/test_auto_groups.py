"""Unit tests for automatic feature groups (src/spsvm/auto_groups.py) and the auto_group option of SequentialProjectionSVM."""
import numpy as np
import pytest
from sklearn.base import clone

from spsvm.auto_groups import correlation_groups, label_strength, similarity
from spsvm.estimator import SequentialProjectionSVM


def blocks(n=400, sizes=(4, 3, 5), noise=0.3, seed=0):
    """Columns in blocks: each block is one latent factor plus noise; y depends on block 0 most, block 2 least."""
    rng = np.random.default_rng(seed)
    cols, latent, truth = [], [], []
    for b, k in enumerate(sizes):
        f = rng.normal(size=n)
        latent.append(f)
        for _ in range(k):
            cols.append(f + noise * rng.normal(size=n))
            truth.append(b)
    X = np.column_stack(cols)
    score = 2.0 * latent[0] + 1.0 * latent[1] + 0.2 * latent[2]
    y = (score + 0.5 * rng.normal(size=n) > 0).astype(int)
    return X, y, np.array(truth)


def as_partition(groups, p):
    lab = np.empty(p, int)
    for k, g in enumerate(groups):
        lab[g] = k
    return lab


def same_partition(a, b):
    """True if two labelings define the same partition (cluster ids may differ)."""
    return all((a[i] == a[j]) == (b[i] == b[j]) for i in range(len(a)) for j in range(len(a)))


def test_similarity_is_symmetric_with_unit_diagonal():
    X, _, _ = blocks()
    S = similarity(X)
    assert S.shape == (X.shape[1], X.shape[1])
    assert np.allclose(S, S.T)
    assert np.allclose(np.diag(S), 1.0)
    assert (S >= 0).all() and (S <= 1).all()


def test_planted_blocks_are_recovered():
    X, y, truth = blocks()
    g = correlation_groups(X, y, n_groups=3, min_size=1)
    assert sorted(len(c) for c in g) == [3, 4, 5]
    assert same_partition(as_partition(g, X.shape[1]), truth)


def test_threshold_cut_also_recovers_blocks():
    X, y, truth = blocks()
    g = correlation_groups(X, y, threshold=0.5, min_size=1)
    assert same_partition(as_partition(g, X.shape[1]), truth)


def test_every_column_is_in_exactly_one_group():
    X, y, _ = blocks(sizes=(2, 6, 1, 4))
    g = correlation_groups(X, y, n_groups=4, min_size=3)
    flat = sorted(c for grp in g for c in grp)
    assert flat == list(range(X.shape[1]))
    assert all(len(grp) >= 3 for grp in g)


def test_strength_order_puts_the_most_label_related_block_first():
    X, y, truth = blocks()
    g = correlation_groups(X, y, n_groups=3, min_size=1, order="strength")
    assert set(truth[g[0]]) == {0}
    st = label_strength(X, y)
    assert st[truth == 0].max() > st[truth == 2].max()


def test_columns_missing_together_are_grouped_by_missingness():
    rng = np.random.default_rng(1)
    n = 500
    X = rng.normal(size=(n, 6))           # independent values: only missingness can link columns
    absent = rng.random(n) < 0.4
    X[absent, 0:3] = np.nan               # columns 0-2 come from one "source", missing for the same rows
    y = rng.integers(0, 2, n)
    g = correlation_groups(X, y, threshold=0.5, min_size=1)
    part = as_partition(g, 6)
    assert part[0] == part[1] == part[2]
    assert part[0] not in {part[3], part[4], part[5]}
    assert len(g) == 4                    # the source block, and the three unrelated columns on their own


def test_estimator_auto_group_resolves_groups_and_runs():
    X, y, truth = blocks()
    genes = np.repeat(np.arange(80), 5)
    m = SequentialProjectionSVM([], auto_group={"n_groups": 3, "min_size": 1}, final="logreg", random_state=0).fit(X, y, groups=genes)
    assert len(m.groups_) == 3 and m.auto_groups_ == m.groups_
    assert same_partition(as_partition(m.groups_, X.shape[1]), truth)
    assert m.transform(X).shape == (len(X), 2)
    assert len(m.stage_transform(X)) == 3
    assert m.predict(X).shape == (len(X),)


def test_hybrid_keeps_fixed_groups_first_and_clusters_the_rest():
    X, y, _ = blocks()
    fixed = [[0, 1, 2, 3]]
    m = SequentialProjectionSVM(fixed, auto_group={"n_groups": 2, "min_size": 1}, final="logreg", random_state=0).fit(X, y)
    assert m.groups_[0] == fixed[0]
    assert sorted(c for g in m.auto_groups_ for c in g) == list(range(4, X.shape[1]))
    m2 = SequentialProjectionSVM(fixed, auto_group={"n_groups": 2, "min_size": 1, "position": "before"}, final="logreg",
                                 random_state=0).fit(X, y)
    assert m2.groups_[-1] == fixed[0]


def test_auto_groups_use_only_the_training_data():
    X, y, _ = blocks()
    tr = np.arange(300)
    m = SequentialProjectionSVM([], auto_group={"n_groups": 3, "min_size": 1}, final="logreg", random_state=0).fit(X[tr], y[tr])
    expected = correlation_groups(X[tr], y[tr].astype(float), n_groups=3, min_size=1)
    assert m.groups_ == expected
    Xt = X.copy()
    Xt[300:] = 0.0                       # test rows changed: groups and training-row transform unaffected
    assert np.allclose(m.transform(Xt[tr]), m.transform(X[tr]))


def test_auto_group_estimator_can_be_cloned_and_refitted():
    X, y, _ = blocks()
    m = SequentialProjectionSVM([], auto_group={"n_groups": 3}, final="logreg", random_state=0)
    a = clone(m).fit(X, y).decision_function(X)
    b = clone(m).fit(X, y).decision_function(X)
    assert np.allclose(a, b)
    assert m.get_params()["auto_group"] == {"n_groups": 3}


def test_no_groups_at_all_is_rejected():
    X, y, _ = blocks()
    with pytest.raises(ValueError):
        SequentialProjectionSVM([], final="logreg").fit(X, y)


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 12])
def test_group_size_caps_every_group(size):
    X, y, _ = blocks(sizes=(4, 3, 5))
    g = correlation_groups(X, y, group_size=size, min_size=1)
    assert sorted(c for grp in g for c in grp) == list(range(12))
    assert all(len(grp) <= size for grp in g)
    assert len(g) >= int(np.ceil(12 / size))


def test_group_size_moves_the_least_attached_columns():
    # blocks of 4, 3 and 5 columns capped at 4: the block of 5 loses one column, the others stay whole
    X, y, truth = blocks(sizes=(4, 3, 5))
    g = correlation_groups(X, y, n_groups=3, group_size=4, min_size=1)
    assert sorted(len(c) for c in g) == [4, 4, 4]
    whole = [set(truth[c]) for c in g]
    assert {0} in whole and sum(len(s) == 1 for s in whole) >= 2


def test_group_size_none_leaves_the_default_unchanged():
    X, y, _ = blocks(sizes=(2, 6, 1, 4))
    assert correlation_groups(X, y, n_groups=4, min_size=3) == correlation_groups(X, y, n_groups=4, min_size=3, kind="both")


def test_min_size_merges_respect_group_size():
    X, y, _ = blocks(sizes=(2, 6, 1, 4))
    g = correlation_groups(X, y, group_size=4, min_size=3)
    assert all(len(grp) <= 4 for grp in g)
    assert sorted(c for grp in g for c in grp) == list(range(13))


def test_values_and_missing_kinds_use_one_signal_each():
    rng = np.random.default_rng(1)
    n = 500
    X = rng.normal(size=(n, 6))
    X[:, 4] = X[:, 3] + 0.1 * rng.normal(size=n)  # columns 3 and 4: related values, never missing
    absent = rng.random(n) < 0.4
    X[absent, 0:3] = np.nan                         # columns 0-2: independent values, missing together
    Sv, Sm = similarity(X, kind="values"), similarity(X, kind="missing")
    assert Sv[3, 4] > 0.9 and Sv[0, 1] < 0.2
    assert Sm[0, 1] > 0.9 and Sm[3, 4] == 0.0
    assert np.allclose(similarity(X, kind="both"), np.maximum(Sv, Sm))


def test_interaction_kind_finds_planted_interactions():
    # y depends on x0*x1 and x2*x3 only (no main effects): correlation sees nothing, the interaction similarity pairs them
    rng = np.random.default_rng(3)
    n = 4000
    X = rng.normal(size=(n, 6))
    y = (1.5 * X[:, 0] * X[:, 1] + 1.5 * X[:, 2] * X[:, 3] + 0.5 * rng.normal(size=n) > 0).astype(int)
    S = similarity(X, kind="interaction", y=y)
    assert np.allclose(S, S.T) and np.allclose(np.diag(S), 1.0)
    assert S[0, 1] > 0.5 and S[2, 3] > 0.5
    assert max(S[0, 2], S[0, 3], S[1, 2], S[1, 4], S[4, 5]) < 0.3
    g = correlation_groups(X, y, n_groups=3, min_size=1, kind="interaction")
    part = as_partition(g, 6)
    assert part[0] == part[1] and part[2] == part[3] and part[0] != part[2]


def test_interaction_kind_needs_the_label_and_unknown_kinds_fail():
    X, y, _ = blocks()
    with pytest.raises(ValueError):
        similarity(X, kind="interaction")
    with pytest.raises(ValueError):
        similarity(X, kind="spearman")


def test_estimator_passes_similarity_and_group_size():
    X, y, _ = blocks()
    m = SequentialProjectionSVM([], auto_group={"group_size": 4, "similarity": "values", "min_size": 1}, final="logreg",
                                random_state=0).fit(X, y)
    assert all(len(g) <= 4 for g in m.groups_) and len(m.groups_) == 3
    expected = correlation_groups(X, y.astype(float), group_size=4, min_size=1, kind="values")
    assert m.groups_ == expected


def test_auto_group_columns_option_limits_the_clustered_columns():
    X, y, _ = blocks()
    m = SequentialProjectionSVM([], auto_group={"columns": [4, 5, 6, 7, 8, 9, 10, 11], "n_groups": 2, "min_size": 1},
                                final="logreg", random_state=0).fit(X, y)
    assert sorted(c for g in m.groups_ for c in g) == [4, 5, 6, 7, 8, 9, 10, 11]
