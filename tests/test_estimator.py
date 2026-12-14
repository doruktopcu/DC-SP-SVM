"""Unit tests for SequentialProjectionSVM (src/spsvm/estimator.py).

Covers CLAUDE.md section 5: output shapes, cross-fitting uses out-of-fold scores,
the residual second coordinate, unit stage directions, determinism and the final options.
Covers the missing-value options (indicators on or off, skipping a whole missing group).
"""
from unittest import mock

import numpy as np
import pytest
from sklearn.datasets import make_classification

import spsvm.estimator as est_module
from spsvm.estimator import SequentialProjectionSVM


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=240, n_features=9, n_informative=5, n_redundant=2,
                               random_state=0)
    groups = np.repeat(np.arange(40), 6)  # 40 pseudo-genes of 6 variants each
    return X, y, groups


GROUPS = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]


def test_transform_shape_is_two_dimensional(data):
    X, y, g = data
    m = SequentialProjectionSVM(GROUPS, random_state=0).fit(X, y, groups=g)
    assert m.transform(X).shape == (len(X), 2)


def test_stage_transform_returns_one_2d_array_per_stage(data):
    X, y, g = data
    m = SequentialProjectionSVM(GROUPS, random_state=0).fit(X, y, groups=g)
    stages = m.stage_transform(X)
    assert len(stages) == len(GROUPS)
    assert all(z.shape == (len(X), 2) for z in stages)


def test_predict_and_probability_shapes(data):
    X, y, g = data
    m = SequentialProjectionSVM(GROUPS, final="logreg", random_state=0).fit(X, y, groups=g)
    assert m.predict(X).shape == (len(X),)
    assert set(np.unique(m.predict(X))) <= set(np.unique(y))
    assert m.decision_function(X).shape == (len(X),)


def test_stage_directions_are_unit_norm(data):
    X, y, g = data
    m = SequentialProjectionSVM(GROUPS, random_state=0).fit(X, y, groups=g)
    for _, _, _, _, W, _, _ in m.stages_:
        assert W.shape[1] == 1
        assert np.linalg.norm(W[:, 0]) == pytest.approx(1.0, abs=1e-9)


def test_cross_fitting_calls_out_of_fold_scores_once_per_stage(data):
    X, y, g = data
    real = est_module.cross_val_predict
    with mock.patch.object(est_module, "cross_val_predict", wraps=real) as cvp:
        SequentialProjectionSVM(GROUPS, cv=5, random_state=0).fit(X, y, groups=g)
    assert cvp.call_count == len(GROUPS)
    for call in cvp.call_args_list:
        assert call.kwargs["method"] == "decision_function"


def test_cross_fitting_off_uses_no_out_of_fold_scores(data):
    X, y, g = data
    with mock.patch.object(est_module, "cross_val_predict") as cvp:
        SequentialProjectionSVM(GROUPS, cv=None, random_state=0).fit(X, y, groups=g)
    cvp.assert_not_called()


def test_cross_fitting_folds_respect_gene_groups(data):
    X, y, g = data
    m = SequentialProjectionSVM(GROUPS, cv=5, random_state=0)
    with mock.patch.object(est_module, "cross_val_predict", wraps=est_module.cross_val_predict) as cvp:
        m.fit(X, y, groups=g)
    folds = cvp.call_args_list[0].kwargs["cv"]
    for tr, te in folds:
        assert set(g[tr]).isdisjoint(set(g[te]))


def test_residual_second_coordinate_is_orthogonal_to_first_on_training_data():
    # One stage, cv=None: in-sample scores are the ones used to build the residual, so the
    # residual direction must be uncorrelated (orthogonal) to the first coordinate.
    X, y = make_classification(n_samples=200, n_features=6, random_state=1)
    m = SequentialProjectionSVM([[0, 1, 2, 3, 4, 5]], cv=None, second_coord="residual",
                                random_state=0).fit(X, y)
    z = m.stage_transform(X)[0]
    centred = z[:, 0] - z[:, 0].mean()
    assert abs(np.dot(centred, z[:, 1])) < 1e-6


def test_residual_and_linear_dir_both_fit_and_differ(data):
    X, y, g = data
    a = SequentialProjectionSVM(GROUPS, second_coord="linear_dir", random_state=0).fit(X, y, groups=g)
    b = SequentialProjectionSVM(GROUPS, second_coord="residual", random_state=0).fit(X, y, groups=g)
    assert not np.allclose(a.transform(X)[:, 1], b.transform(X)[:, 1])


def test_linear_stage_kernel_runs(data):
    X, y, g = data
    m = SequentialProjectionSVM(GROUPS, stage_kernel="linear", random_state=0).fit(X, y, groups=g)
    assert m.transform(X).shape == (len(X), 2)


@pytest.mark.parametrize("final", ["rbf", "rbf_tuned", "logreg"])
def test_all_final_options_fit_and_predict(data, final):
    X, y, g = data
    m = SequentialProjectionSVM(GROUPS, final=final, random_state=0).fit(X, y, groups=g)
    assert m.predict(X).shape == (len(X),)


def test_same_seed_gives_same_predictions(data):
    X, y, g = data
    a = SequentialProjectionSVM(GROUPS, random_state=3).fit(X, y, groups=g).predict(X)
    b = SequentialProjectionSVM(GROUPS, random_state=3).fit(X, y, groups=g).predict(X)
    assert np.array_equal(a, b)


def test_fit_without_groups_argument_still_works(data):
    X, y, _ = data
    m = SequentialProjectionSVM(GROUPS, random_state=0).fit(X, y)
    assert m.transform(X).shape == (len(X), 2)


@pytest.mark.parametrize("d", [3, 4])
def test_d_greater_than_two_gives_d_coordinates_per_stage(data, d):
    X, y, g = data
    m = SequentialProjectionSVM(GROUPS, d=d, random_state=0).fit(X, y, groups=g)
    assert m.transform(X).shape == (len(X), d)
    assert all(z.shape == (len(X), d) for z in m.stage_transform(X))


def test_d3_directions_are_orthonormal(data):
    X, y, g = data
    m = SequentialProjectionSVM(GROUPS, d=3, random_state=0).fit(X, y, groups=g)
    for _, _, _, _, W, _, _ in m.stages_:
        assert W.shape[1] == 2
        assert np.allclose(W.T @ W, np.eye(2), atol=1e-6)


def test_d3_works_with_residual_and_logreg_final(data):
    X, y, g = data
    m = SequentialProjectionSVM(GROUPS, d=3, second_coord="residual", final="logreg",
                                random_state=0).fit(X, y, groups=g)
    assert m.transform(X).shape == (len(X), 3)
    assert m.predict(X).shape == (len(X),)


def test_first_two_coordinates_of_d3_match_d2_at_stage_one(data):
    # Extra directions are fitted after deflation, so stage-1 coordinates 1 and 2 do not change.
    X, y, g = data
    one = [GROUPS[0]]
    z2 = SequentialProjectionSVM(one, d=2, random_state=0).fit(X, y, groups=g).stage_transform(X)[0]
    z3 = SequentialProjectionSVM(one, d=3, random_state=0).fit(X, y, groups=g).stage_transform(X)[0]
    assert np.allclose(z3[:, :2], z2)


def test_d_below_two_is_rejected(data):
    X, y, g = data
    with pytest.raises(ValueError):
        SequentialProjectionSVM(GROUPS, d=1).fit(X, y, groups=g)


@pytest.fixture(scope="module")
def data_with_missing_group(data):
    X, y, g = data
    X = X.copy()
    X[:40, 3:6] = np.nan      # group 2 missing for the first 40 variants
    X[40:60, 0:3] = np.nan    # group 1 missing for the next 20
    return X, y, g


def test_add_indicator_false_removes_indicator_columns(data_with_missing_group):
    X, y, g = data_with_missing_group
    m = SequentialProjectionSVM(GROUPS, add_indicator=False, random_state=0).fit(X, y, groups=g)
    assert all(stage[1].indicator_ is None for stage in m.stages_)
    m2 = SequentialProjectionSVM(GROUPS, random_state=0).fit(X, y, groups=g)
    assert m2.stages_[1][1].indicator_ is not None


def test_skip_carries_previous_point_for_a_missing_group(data_with_missing_group):
    X, y, g = data_with_missing_group
    m = SequentialProjectionSVM(GROUPS, missing="skip", random_state=0).fit(X, y, groups=g)
    s = m.stage_transform(X)
    assert np.allclose(s[1][:40], s[0][:40])          # stage 2 skipped: z_2 = z_1
    assert not np.allclose(s[1][100:], s[0][100:])    # other variants do go through stage 2


def test_skip_first_stage_missing_gives_zero_point(data_with_missing_group):
    X, y, g = data_with_missing_group
    m = SequentialProjectionSVM(GROUPS, missing="skip", random_state=0).fit(X, y, groups=g)
    assert np.allclose(m.stage_transform(X)[0][40:60], 0.0)


def test_skip_equals_impute_when_no_whole_group_is_missing(data):
    X, y, g = data
    a = SequentialProjectionSVM(GROUPS, missing="skip", random_state=0).fit(X, y, groups=g).transform(X)
    b = SequentialProjectionSVM(GROUPS, missing="impute", random_state=0).fit(X, y, groups=g).transform(X)
    assert np.array_equal(a, b)


def test_skip_trains_and_predicts_with_logistic_final(data_with_missing_group):
    X, y, g = data_with_missing_group
    m = SequentialProjectionSVM(GROUPS, missing="skip", final="logreg", d=3, random_state=0).fit(X, y, groups=g)
    assert m.transform(X).shape == (len(X), 3)
    assert m.predict(X).shape == (len(X),)


def test_invalid_missing_option_is_rejected(data):
    X, y, g = data
    with pytest.raises(ValueError):
        SequentialProjectionSVM(GROUPS, missing="drop").fit(X, y, groups=g)


def test_linear_stages_with_orth_have_two_distinct_axes(data):
    X, y, g = data
    dup = SequentialProjectionSVM(GROUPS, stage_kernel="linear", random_state=0).fit(X, y, groups=g).transform(X)
    orth = SequentialProjectionSVM(GROUPS, stage_kernel="linear", second_coord="orth", random_state=0).fit(X, y, groups=g).transform(X)
    assert abs(np.corrcoef(dup[:, 0], dup[:, 1])[0, 1]) > 0.99      # the default repeats the score
    assert abs(np.corrcoef(orth[:, 0], orth[:, 1])[0, 1]) < 0.9     # orth gives a different axis


def test_orth_direction_is_orthogonal_to_first_linear_direction(data):
    from sklearn.svm import LinearSVC
    X, y, g = data
    m = SequentialProjectionSVM([GROUPS[0]], second_coord="orth", random_state=0).fit(X, y, groups=g)
    idx, imputer, scaler, svm, W, f_mean, beta = m.stages_[0]
    A = scaler.transform(imputer.transform(X[:, idx]))
    w1 = LinearSVC(C=1.0, dual=False, max_iter=5000).fit(A, y).coef_.ravel()
    w1 = w1 / np.linalg.norm(w1)
    assert abs(float(w1 @ W[:, 0])) < 1e-8
    assert np.linalg.norm(W[:, 0]) == pytest.approx(1.0, abs=1e-9)


@pytest.fixture(scope="module")
def imbalanced():
    X, y = make_classification(n_samples=300, n_features=9, n_informative=5, n_redundant=2, weights=[0.8, 0.2],
                               random_state=1)
    return X, y, np.repeat(np.arange(50), 6)


def test_class_weight_reaches_every_model(imbalanced):
    X, y, g = imbalanced
    m = SequentialProjectionSVM(GROUPS[:2], final="logreg", class_weight="balanced", random_state=0).fit(X, y, groups=g)
    assert all(s[3].class_weight == "balanced" for s in m.stages_)
    assert m.final_.class_weight == "balanced"
    assert m._linear().class_weight == "balanced"
    lin = SequentialProjectionSVM(GROUPS[:2], stage_kernel="linear", class_weight="balanced", gamma_mult=2.0)
    assert lin._stage_model().class_weight == "balanced"
    assert SequentialProjectionSVM(GROUPS, gamma_mult=2.0, class_weight="balanced")._stage_model().class_weight == "balanced"


def test_balanced_class_weight_raises_minority_recall(imbalanced):
    X, y, g = imbalanced
    plain = SequentialProjectionSVM(GROUPS, final="logreg", random_state=0).fit(X, y, groups=g)
    bal = SequentialProjectionSVM(GROUPS, final="logreg", class_weight="balanced", random_state=0).fit(X, y, groups=g)
    assert (bal.predict(X)[y == 1] == 1).mean() >= (plain.predict(X)[y == 1] == 1).mean()
    assert (bal.predict(X) == 1).mean() > (plain.predict(X) == 1).mean()


def test_default_class_weight_and_cache_size_do_not_change_the_model(data):
    X, y, g = data
    a = SequentialProjectionSVM(GROUPS, random_state=0).fit(X, y, groups=g)
    b = SequentialProjectionSVM(GROUPS, random_state=0, class_weight=None, cache_size=1000).fit(X, y, groups=g)
    np.testing.assert_allclose(a.transform(X), b.transform(X))
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
