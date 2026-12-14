"""Sequential Projection SVM (SP-SVM), first version for ClinVar.

Refactored from pilot/spsvm_pilot_kernel.py (KSeqSVM). At stage t:
  a_t = standardise([z_(t-1), impute(x_(B_t))])
  z_t = (f_t(a_t), w_t^T a_t)
f_t is an RBF-SVM decision function, cross-fitted during training (out-of-fold scores
feed the next stage). The second coordinate depends on second_coord:
  "linear_dir": w_t is the unit linear-SVM direction on a_t, as in the pilot.
  "residual":   each column of a_t is first regressed on f_t (training data) and the
                linear-SVM direction is fitted on the residuals, so coordinate 2 carries
                evidence that f_t does not already explain linearly (design choice D4).
  "orth":       the first linear-SVM direction w_1 on a_t is removed from a_t and the next direction is
                fitted on what is left (and made exactly orthogonal to w_1), so coordinate 2 is a second,
                orthogonal linear direction, as in the pilot (design choices D1 and D4). With RBF stages
                coordinate 1 stays the RBF score; with linear stages ("stage_kernel='linear'") the stage
                score is itself linear, so "linear_dir" would repeat it and "orth" gives a real second axis.
With d > 2 (design choice D6) extra coordinates come from further linear-SVM directions: each is
fitted after deflating the earlier directions out of the stage input, so the d - 1 directions
are orthonormal. d = 2 reproduces the original behaviour exactly.
A final classifier (RBF-SVM, tuned RBF-SVM or logistic regression) classifies z_T.

Missing values (design choice D5), controlled by two options:
  add_indicator: median-impute each group and add one missing-value indicator per column that has NaNs
                 in the training data (default True); False imputes only.
  missing="skip": a variant whose whole group is missing skips that stage and keeps z_(t-1) (z = 0 if
                 the first stage is skipped). The stage is trained only on variants that have the group.
                 The default "impute" runs every variant through every stage.

Automatic groups (auto_group, a dict or None): columns without an obvious family are clustered inside fit, on the
training data only (spsvm.auto_groups.correlation_groups: rank correlation of values or of missingness; spectral
clustering into n_groups, or an average-linkage tree cut at a similarity threshold), and each cluster becomes a stage. Keys: "columns" (indices to cluster; default every column not in a fixed
group), "n_groups" (number of clusters) or "threshold" (similarity cut, default 0.5), "group_size" (largest number of columns
per group; sets n_groups = ceil(p / group_size) if n_groups is not given), "similarity" ("both", default, "values", "missing" or
the supervised "interaction"; see spsvm.auto_groups), "min_size" (default 3), "order" ("strength", "size" or "given") and
"position" ("after" the fixed groups, default, or "before"). The resolved stage groups
are stored as groups_ and the automatic ones as auto_groups_. With groups=[] every stage is automatic.
"method": "dc" (Step 19) clusters the columns by dynamic clustering with adaptive distances instead (spsvm.dc_groups, after
Sabri et al. 2024): keys "n_groups" or "group_size" (free mode), or "prior" (a priori groups of columns, as column indices of
X; each is split into hidden subgroups) with "n_sub" (int, list or "silhouette") and "objective" ("separation", Sabri et al.
Eq. 7, or "compact", no separation term); "beta" (default 2), "centre" ("eq12" or "mean"), "n_init" (10), "min_size"
(default 1 here), "order", "random_state" (0). Diagnostics in auto_info_.

class_weight (None or "balanced") is passed to every stage SVM, every linear-SVM direction and the final classifier, for
data at the natural class ratio; on balanced data it changes nothing. cache_size is libsvm's kernel cache in MB (speed only).

Not yet here (see CLAUDE.md): group-order search inside the estimator, calibration.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from .auto_groups import correlation_groups
from .dc_groups import dc_groups


class ScaledGammaSVC(BaseEstimator, ClassifierMixin):
    """RBF-SVM whose gamma is gamma_mult times sklearn's "scale" value, 1 / (n_features * X.var()), recomputed
    on whatever data it is fitted on (so cross-fitting folds behave like plain gamma="scale")."""
    def __init__(self, C=1.0, gamma_mult=1.0, class_weight=None, cache_size=200):
        self.C = C
        self.gamma_mult = gamma_mult
        self.class_weight = class_weight
        self.cache_size = cache_size

    def fit(self, X, y):
        self.svc_ = SVC(kernel="rbf", C=self.C, gamma=self.gamma_mult / (X.shape[1] * X.var() + 1e-12),
                        class_weight=self.class_weight, cache_size=self.cache_size).fit(X, y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(X)

    def predict(self, X):
        return self.svc_.predict(X)


class SequentialProjectionSVM(BaseEstimator, ClassifierMixin):
    def __init__(self, groups, C=1.0, gamma="scale", cv=5, second_coord="linear_dir",
                 stage_kernel="rbf", final="rbf", random_state=0, d=2, add_indicator=True, missing="impute",
                 gamma_mult=1.0, keep_stage_z=False, auto_group=None, class_weight=None, cache_size=200):
        self.groups = groups          # list of column-index lists, in stage order
        self.class_weight = class_weight  # None or "balanced": passed to every stage SVM, direction and the final classifier
        self.cache_size = cache_size  # libsvm kernel cache (MB) of the RBF-SVMs; changes speed only, not the result
        self.auto_group = auto_group  # None, or a dict: cluster the remaining columns into stages inside fit
        self.C = C
        self.gamma = gamma
        self.cv = cv                  # cross-fitting folds; None = off (ablation D2)
        self.second_coord = second_coord
        self.stage_kernel = stage_kernel  # "rbf" or "linear" (ablation D1)
        self.final = final            # "rbf", "rbf_tuned" (C by inner CV), "logreg"
        self.random_state = random_state
        self.d = d                    # map dimension per stage: f_t plus d - 1 directions (D6)
        self.add_indicator = add_indicator  # missing-value indicator columns (D5 ablation)
        self.missing = missing        # "impute" (default) or "skip" a stage whose whole group is missing (D5)
        self.gamma_mult = gamma_mult  # stage-SVM gamma = gamma_mult * "scale" (1.0 = sklearn default)
        self.keep_stage_z = keep_stage_z  # store the out-of-fold z_t of every stage as stage_z_train_ (interpretability)

    def _present(self, X, idx):
        """Rows that have at least one value in the group (all rows unless missing == "skip")."""
        if self.missing != "skip":
            return np.ones(len(X), bool)
        return ~np.isnan(X[:, idx]).all(axis=1)

    def _carry(self, z, new, rows, n):
        """z_t for all rows: the new points for `rows`, the previous point (or 0) for the rest."""
        out = np.zeros((n, self.d)) if z is None else z.copy()
        out[rows] = new
        return out

    def _svm(self):
        return SVC(kernel="rbf", C=self.C, gamma=self.gamma, class_weight=self.class_weight, cache_size=self.cache_size)

    def _linear(self):
        return LinearSVC(C=self.C, dual=False, max_iter=5000, class_weight=self.class_weight)

    def _stage_model(self):
        if self.stage_kernel == "linear":
            return self._linear()
        if self.gamma_mult == 1.0:
            return self._svm()
        return ScaledGammaSVC(C=self.C, gamma_mult=self.gamma_mult, class_weight=self.class_weight, cache_size=self.cache_size)

    def _final_model(self):
        if self.final == "logreg":
            return LogisticRegression(max_iter=2000, class_weight=self.class_weight)
        if self.final == "rbf_tuned":
            inner = StratifiedKFold(3, shuffle=True, random_state=self.random_state)
            return GridSearchCV(self._svm(), {"C": [0.1, 1.0, 10.0]}, cv=inner, scoring="roc_auc")
        return self._svm()

    def _directions(self, B, y):
        """d - 1 orthonormal linear-SVM directions; each is fitted after deflating the earlier ones."""
        cols, R = [], B
        for _ in range(self.d - 1):
            w = self._linear().fit(R, y).coef_.ravel()
            w = w / (np.linalg.norm(w) + 1e-12)
            cols.append(w)
            R = R - np.outer(R @ w, w)
        return np.column_stack(cols)

    def _stage_input(self, z, X, idx, imputer):
        block = imputer.transform(X[:, idx])
        return block if z is None else np.hstack([z, block])

    def _resolve_groups(self, X, y):
        """Fixed groups plus, if auto_group is set, the clusters of the remaining columns (training data only)."""
        fixed = [list(g) for g in self.groups]
        if self.auto_group is None:
            return fixed, []
        cfg = dict(self.auto_group)
        used = {c for g in fixed for c in g}
        cols = list(cfg.get("columns") if cfg.get("columns") is not None else [c for c in range(X.shape[1]) if c not in used])
        y01 = (y == self.classes_[-1]).astype(float)
        method = cfg.get("method", "similarity")
        if method == "dc":
            pos = {c: i for i, c in enumerate(cols)}
            prior = cfg.get("prior")
            clusters, self.auto_info_ = dc_groups(
                X[:, cols], y01, n_groups=cfg.get("n_groups"), group_size=cfg.get("group_size"),
                prior=None if prior is None else [[pos[c] for c in g] for g in prior], n_sub=cfg.get("n_sub", 2),
                beta=cfg.get("beta", 2.0), centre=cfg.get("centre", "eq12"), n_init=cfg.get("n_init", 10),
                min_size=cfg.get("min_size", 1), order=cfg.get("order", "strength"), random_state=cfg.get("random_state", 0),
                objective=cfg.get("objective", "separation"), return_info=True)
            self.auto_info_.pop("profiles", None)
        elif method == "similarity":
            clusters = correlation_groups(X[:, cols], y01, n_groups=cfg.get("n_groups"),
                                          threshold=cfg.get("threshold", 0.5), min_size=cfg.get("min_size", 3),
                                          order=cfg.get("order", "strength"), kind=cfg.get("similarity", "both"),
                                          group_size=cfg.get("group_size"))
        else:
            raise ValueError("auto_group method must be 'similarity' or 'dc'")
        auto = [[cols[i] for i in c] for c in clusters]
        return (auto + fixed if cfg.get("position", "after") == "before" else fixed + auto), auto

    def fit(self, X, y, groups=None):
        if self.d < 2:
            raise ValueError("d must be at least 2: coordinate 1 is the stage score")
        if self.missing not in ("impute", "skip"):
            raise ValueError("missing must be 'impute' or 'skip'")
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        groups = None if groups is None else np.asarray(groups)
        self.classes_ = np.unique(y)
        n = len(X)
        self.groups_, self.auto_groups_ = self._resolve_groups(X, y)
        if not self.groups_:
            raise ValueError("no stage groups: pass groups, auto_group, or both")

        def make_folds(Xs, ys, gs):
            if self.cv is None:
                return None
            if gs is not None:
                return list(StratifiedGroupKFold(self.cv, shuffle=True, random_state=self.random_state).split(Xs, ys, gs))
            return list(StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state).split(Xs, ys))

        folds_all = make_folds(X, y, groups)
        self.stages_ = []
        self.stage_z_train_ = []
        z = None
        for idx in self.groups_:
            present = self._present(X, idx)
            if present.all():
                rows, Xs, ys, zs, folds = None, X, y, z, folds_all
            else:
                rows = np.flatnonzero(present)
                Xs, ys = X[rows], y[rows]
                zs = None if z is None else z[rows]
                folds = make_folds(Xs, ys, None if groups is None else groups[rows])
            imputer = SimpleImputer(strategy="median", add_indicator=self.add_indicator).fit(Xs[:, idx])
            scaler = StandardScaler().fit(self._stage_input(zs, Xs, idx, imputer))
            A = scaler.transform(self._stage_input(zs, Xs, idx, imputer))
            svm = self._stage_model().fit(A, ys)
            if folds is None:
                f = svm.decision_function(A)
            else:
                f = cross_val_predict(self._stage_model(), A, ys, cv=folds, method="decision_function")
            if self.second_coord == "residual":
                f_mean = f.mean()
                fc = f - f_mean
                beta = A.T @ fc / (fc @ fc + 1e-12)
                B = A - np.outer(fc, beta)
            elif self.second_coord == "orth":
                w1 = self._linear().fit(A, ys).coef_.ravel()
                w1 = w1 / (np.linalg.norm(w1) + 1e-12)
                W = self._directions(A - np.outer(A @ w1, w1), ys)
                W = W - np.outer(w1, w1 @ W)
                W = W / (np.linalg.norm(W, axis=0) + 1e-12)
                f_mean, beta, B = 0.0, None, A
            else:
                f_mean, beta, B = 0.0, None, A
            if self.second_coord != "orth":
                W = self._directions(B, ys)
            new = np.column_stack([f, B @ W])
            z = new if rows is None else self._carry(z, new, rows, n)
            self.stages_.append((idx, imputer, scaler, svm, W, f_mean, beta))
            if self.keep_stage_z:
                self.stage_z_train_.append(z.copy())
        self.final_ = self._final_model().fit(z, y)
        return self

    def stage_transform(self, X):
        """z_t for every stage, each of shape (n, d)."""
        X = np.asarray(X, dtype=float)
        n = len(X)
        out, z = [], None
        for idx, imputer, scaler, svm, W, f_mean, beta in self.stages_:
            present = self._present(X, idx)
            if present.all():
                A = scaler.transform(self._stage_input(z, X, idx, imputer))
                f = svm.decision_function(A)
                B = A if beta is None else A - np.outer(f - f_mean, beta)
                z = np.column_stack([f, B @ W])
            else:
                rows = np.flatnonzero(present)
                if len(rows) == 0:
                    z = np.zeros((n, self.d)) if z is None else z
                else:
                    A = scaler.transform(self._stage_input(None if z is None else z[rows], X[rows], idx, imputer))
                    f = svm.decision_function(A)
                    B = A if beta is None else A - np.outer(f - f_mean, beta)
                    z = self._carry(z, np.column_stack([f, B @ W]), rows, n)
            out.append(z)
        return out

    def transform(self, X):
        return self.stage_transform(X)[-1]

    def decision_function(self, X):
        return self.final_.decision_function(self.transform(X))

    def predict(self, X):
        return self.final_.predict(self.transform(X))
