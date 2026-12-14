"""Unit tests for the substitution features (src/spsvm/substitution.py), the feature-group definitions
(src/spsvm/feature_groups.py) and the projection baselines (src/spsvm/baselines.py)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from spsvm.baselines import FULL_DIM, LOW_DIM, OneShotSVMProjection, PLSProjection
from spsvm.feature_groups import GROUPS, SAFE_GROUPS
from spsvm.substitution import BLOSUM, COLUMNS, features, grantham, parse_change


# ------------------------------------------------------------------ substitution features
@pytest.mark.parametrize("a,b,published", [("S", "R", 110), ("L", "I", 5), ("C", "W", 215), ("D", "E", 45), ("G", "R", 125), ("R", "K", 26)])
def test_grantham_distance_matches_published_values(a, b, published):
    # Grantham (1974), Table 2; the formula reproduces the published integers within one unit
    assert abs(grantham(a, b) - published) <= 1.0


def test_grantham_is_symmetric_and_zero_on_identity():
    for a, b in [("A", "V"), ("K", "E"), ("W", "G")]:
        assert grantham(a, b) == pytest.approx(grantham(b, a))
    assert grantham("L", "L") == 0


def test_blosum62_is_symmetric_with_known_entries():
    assert (BLOSUM.values == BLOSUM.values.T).all()
    assert BLOSUM.loc["W", "W"] == 11 and BLOSUM.loc["C", "C"] == 9 and BLOSUM.loc["A", "R"] == -1


def test_parse_change_reads_missense_and_rejects_other_changes():
    wt, mut = parse_change(["p.Glu36Gly", "p.Arg205Gln", "p.Ter10Arg", "p.Gly12=", "p.Leu5Leu", None])
    assert list(wt[:2]) == ["E", "R"] and list(mut[:2]) == ["G", "Q"]
    assert wt[2:].isna().all() and mut[2:].isna().all()   # stop, synonymous notation, same residue, missing


def test_features_have_the_19_columns_and_expected_values():
    f = features(["p.Gly12Arg", "p.Cys5Pro", "p.Ter1Arg"], ["G", "T", "A"], ["A", "G", "G"])
    assert list(f.columns) == COLUMNS and len(COLUMNS) == 19
    g = f.iloc[0]
    assert g.sub_blosum62 == BLOSUM.loc["G", "R"]
    assert g.sub_charge_wt == 0 and g.sub_charge_mut == 1
    assert g.sub_wt_gly == 1 and g.sub_mut_pro == 0
    assert g.sub_d_vol == pytest.approx(124 - 3)
    assert g.sub_transition == 1                           # G>A is a transition
    c = f.iloc[1]
    assert c.sub_wt_cys == 1 and c.sub_mut_pro == 1 and c.sub_transition == 0   # T>G is a transversion
    assert f.iloc[2].drop("sub_transition").isna().all()   # not a missense change


# ------------------------------------------------------------------ feature-group definitions
def test_safe_groups_are_disjoint_and_have_29_columns():
    cols = [c for g in SAFE_GROUPS for c in GROUPS[g]]
    assert len(cols) == len(set(cols)) == 29
    assert [len(GROUPS[g]) for g in SAFE_GROUPS] == [9, 12, 8]


def test_no_removed_predictor_is_a_safe_feature():
    safe = {c for g in SAFE_GROUPS for c in GROUPS[g]}
    for g in ("protein_predictors_removed", "protein_predictors_tier_b"):
        assert not safe & set(GROUPS[g])


def test_no_clinvar_column_is_a_feature():
    assert not [c for g in GROUPS.values() for c in g if c.startswith(("clinvar__", "clinvar_acmg__"))]


# ------------------------------------------------------------------ projection baselines
@pytest.fixture(scope="module")
def xy():
    return make_classification(n_samples=300, n_features=12, n_informative=6, random_state=0)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_one_shot_projection_directions_are_orthonormal(xy, d):
    X, y = xy
    p = OneShotSVMProjection(d).fit(X, y)
    assert p.transform(X).shape == (len(X), d)
    assert np.allclose(p.W_.T @ p.W_, np.eye(d), atol=1e-6)


def test_pls_projection_returns_scores(xy):
    X, y = xy
    assert PLSProjection(2).fit(X, y).transform(X).shape == (len(X), 2)


@pytest.mark.parametrize("name", sorted(FULL_DIM) + sorted(LOW_DIM))
def test_every_baseline_fits_with_missing_values(xy, name):
    X, y = xy
    X = X.copy()
    X[::7, 0] = np.nan
    X[::11, 3] = np.nan
    m = (FULL_DIM.get(name) or LOW_DIM.get(name))[0]().fit(X, y)
    assert m.predict(X).shape == (len(X),)
    assert (m.predict(X) == y).mean() > 0.6
