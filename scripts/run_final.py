"""Final benchmark on the clean standard (Step 13). python scripts/run_final.py <mode> <repeat> [subsample]

One protocol for every number of the final report. Data: data/clinvar_base_data_s/clean_<subsample>.csv.gz (default 10k_seed0,
5,000 per class from the 199,011 clean variants). Features: the 29 audited annotation features (C 0-8 conservation, A 9-20 allele
frequency, P 21-28 protein predictors). Folds: gene-disjoint StratifiedGroupKFold, 5 folds, random_state = repeat, the same folds
as scripts/run_standard.py. One repeat per call, so repeats can run in parallel.

MAIN = SP-SVM with two stages C | A+P, RBF stages, cross-fitting over 5 gene-grouped folds, pilot second coordinate (linear-SVM
direction), median imputation with missing indicators, d = 2, logistic-regression final classifier. The partition was
pre-specified from the earlier nested choice (results/partition_nested_*, chosen in 14 of 15 folds on the earlier subsample);
its nested choice on the clean data is in results/std_10k_seed0_* (run_standard.py).

modes:
  core   baselines (full dimension, low-dimension projections, SVM-RFE) and the SP-SVM ablations D1, D2, D4, D5, D6
  extra  low-dimension baselines with a logistic-regression final classifier (the same final as MAIN)
  order  D3: every order of the three groups (3 stages), the reversed two-stage order, a random order, greedy order by inner CV
  tuned  nested tuning, inner 3-fold gene-grouped CV: C of LR / linear SVM, C and gamma of the RBF-SVM, stage C x gamma of MAIN
  calib  predicted probabilities: Brier score, log loss, ECE; pooled test predictions for the reliability plot
  leak   random (not gene-grouped) folds, to show the leakage gap (optimistic by design)
  robust the main comparison only (other subsamples: 10k_seed21_disjoint, ..., 30k_seed0)
  full   linear models and naive Bayes on all 199,011 clean variants (subsample v2, natural class ratio)
  timing fit and predict time of the main methods on fold 0 of repeat 0 (run alone, nothing else on the machine)
Writes results/final_<subsample>_<mode>_r<repeat>.csv (rewritten after every fold). Python 3.12.1 / scikit-learn 1.6.0.
"""
import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.baselines import FULL_DIM, LOW_DIM, OneShotSVMProjection, _prep, _rbf  # noqa: E402
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402
from run_remaining import metric_row, score_of  # noqa: E402
from run_spsvm_variants import CAP, N_SPLITS  # noqa: E402

D, RES, INFO = ROOT / "data" / "clinvar_base_data_s", ROOT / "results", run_info()
C_, A_, P_ = list(range(0, 9)), list(range(9, 21)), list(range(21, 29))
GR = {"C": C_, "A": A_, "P": P_}
MAIN_G, THREE = [C_, A_ + P_], [C_, A_, P_]


def load(sub):
    df = pd.read_csv(D / f"clean_{sub}.csv.gz", low_memory=False)
    return df, load_features(df, CAP), df["label"].to_numpy(int), df["base__hugo"].to_numpy()


def SP(groups, **kw):
    kw.setdefault("final", "logreg")
    return ("sp", lambda rep: SequentialProjectionSVM(groups, random_state=rep, **kw))


def BASE(make):
    return ("base", lambda rep: make())


def rfe(k):
    return BASE(lambda: make_pipeline(*_prep(), RFE(LinearSVC(C=1.0, dual=False, max_iter=5000), n_features_to_select=k, step=1), _rbf()))


BASELINES = {**{k: BASE(v[0]) for k, v in FULL_DIM.items()}, **{k: BASE(v[0]) for k, v in LOW_DIM.items()},
             "oneshot3_rbf": BASE(lambda: make_pipeline(*_prep(), OneShotSVMProjection(3), StandardScaler(), _rbf())),
             "svm_rfe_2": rfe(2), "svm_rfe_3": rfe(3), "svm_rfe_10": rfe(10)}
SPV = {
    "sp_main": SP(MAIN_G),
    "sp_main_rbf_final": SP(MAIN_G, final="rbf"),
    "sp_3stage": SP(THREE),
    "d1_main_linear_stages": SP(MAIN_G, stage_kernel="linear", second_coord="orth"),
    "d1_3stage_linear_stages": SP(THREE, stage_kernel="linear", second_coord="orth"),
    "d2_main_no_crossfit": SP(MAIN_G, cv=None),
    "d2_3stage_no_crossfit": SP(THREE, cv=None),
    "d4_main_residual": SP(MAIN_G, second_coord="residual"),
    "d4_main_orth": SP(MAIN_G, second_coord="orth"),
    "d5_main_no_indicator": SP(MAIN_G, add_indicator=False),
    "d5_main_skip_group": SP(MAIN_G, missing="skip"),
    "d5_3stage_no_indicator": SP(THREE, add_indicator=False),
    "d5_3stage_skip_group": SP(THREE, missing="skip"),
    "d5_3stage_skip_no_indicator": SP(THREE, missing="skip", add_indicator=False),
    "d6_main_d3": SP(MAIN_G, d=3),
    "d6_main_d4": SP(MAIN_G, d=4),
    "d6_3stage_d3": SP(THREE, d=3),
    "d6_1stage": SP([C_ + A_ + P_]),
    "d6_2stage_CA_P": SP([C_ + A_, P_]),
    "d6_6stage_halves": SP([C_[:4], C_[4:], A_[:6], A_[6:], P_[:4], P_[4:]]),
}
ROBUST = {k: BASELINES[k] for k in ("logistic_regression", "linear_svm", "rbf_svm")}
ROBUST.update({k: SPV[k] for k in ("sp_main", "sp_3stage", "d6_1stage")})


def folds(X, y, genes, rep, grouped=True):
    if grouped:
        return enumerate(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes))
    return enumerate(StratifiedKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y))


def inner(X, y, genes, rep):
    return list(StratifiedGroupKFold(3, shuffle=True, random_state=rep).split(X, y, genes))


def fit_eval(name, spec, rep, k, X, y, genes, tr, te, grouped=True, **extra):
    kind, make = spec
    m = make(rep)
    t = time.perf_counter()
    if kind == "sp":
        m.fit(X[tr], y[tr], groups=genes[tr] if grouped else None)
    else:
        m.fit(X[tr], y[tr])
    fit_s = time.perf_counter() - t
    row = {"variant": name, "repeat": rep, "fold": k, "n_train": len(tr), "n_test": len(te),
           **metric_row(y[te], m.predict(X[te]), score_of(m, X[te])), "fit_s": fit_s, **extra}
    if kind == "sp":
        z = m.transform(X[te])
        row["coord_correlation"] = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
    return {**row, **INFO}, m


def run(variants, rep, sub, mode, grouped=True):
    df, X, y, genes = load(sub)
    rows = []
    for k, (tr, te) in folds(X, y, genes, rep, grouped):
        for name, spec in variants.items():
            rows.append(fit_eval(name, spec, rep, k, X, y, genes, tr, te, grouped)[0])
        print(sub, mode, "repeat", rep, "fold", k, "done", flush=True)
        pd.DataFrame(rows).to_csv(RES / f"final_{sub}_{mode}_r{rep}.csv", index=False)


def mode_core(rep, sub):
    run({**BASELINES, **SPV}, rep, sub, "core")


def mode_extra(rep, sub):
    """Low-dimension baselines with the same logistic-regression final classifier as the main SP-SVM (fair control for the final)."""
    from sklearn.cross_decomposition import PLSRegression  # noqa: F401
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from spsvm.baselines import PLSProjection
    lr = lambda: LogisticRegression(max_iter=2000)
    v = {"oneshot2_logreg": BASE(lambda: make_pipeline(*_prep(), OneShotSVMProjection(2), StandardScaler(), lr())),
         "oneshot3_logreg": BASE(lambda: make_pipeline(*_prep(), OneShotSVMProjection(3), StandardScaler(), lr())),
         "pls2_logreg": BASE(lambda: make_pipeline(*_prep(), PLSProjection(2), StandardScaler(), lr())),
         "pca2_logreg": BASE(lambda: make_pipeline(*_prep(), PCA(2), StandardScaler(), lr())),
         "lda1_logreg": BASE(lambda: make_pipeline(*_prep(), LinearDiscriminantAnalysis(n_components=1), lr()))}
    run(v, rep, sub, "extra")


def mode_robust(rep, sub):
    run(ROBUST, rep, sub, "robust")


def mode_leak(rep, sub):
    run({**ROBUST}, rep, sub, "leak", grouped=False)


def mode_full(rep, sub):
    v = {"logistic_regression": BASELINES["logistic_regression"], "linear_svm": BASELINES["linear_svm"], "gaussian_nb": BASELINES["gaussian_nb"],
         "logistic_regression_balanced": BASE(lambda: make_pipeline(*_prep(), LogisticRegression(max_iter=2000, class_weight="balanced"))),
         "linear_svm_balanced": BASE(lambda: make_pipeline(*_prep(), LinearSVC(C=1.0, dual=False, max_iter=5000, class_weight="balanced")))}
    run(v, rep, sub, "full")


def mode_order(rep, sub):
    df, X, y, genes = load(sub)
    fixed = {f"d3_order_{''.join(p)}": SP([GR[g] for g in p]) for p in itertools.permutations("CAP")}
    fixed["d3_main_reversed_AP_C"] = SP([A_ + P_, C_])
    rows = []
    for k, (tr, te) in folds(X, y, genes, rep):
        for name, spec in fixed.items():
            rows.append(fit_eval(name, spec, rep, k, X, y, genes, tr, te)[0])
        perm = list(np.random.default_rng(1000 * rep + k).permutation(list("CAP")))
        rows.append(fit_eval("d3_order_random", SP([GR[g] for g in perm]), rep, k, X, y, genes, tr, te, order="".join(perm))[0])
        cv = inner(X[tr], y[tr], genes[tr], rep)

        def inner_auc(order):
            sc = []
            for a, b in cv:
                m = SequentialProjectionSVM([GR[g] for g in order], final="logreg", random_state=rep).fit(X[tr][a], y[tr][a], groups=genes[tr][a])
                sc.append(roc_auc_score(y[tr][b], m.decision_function(X[tr][b])))
            return float(np.mean(sc))

        chosen, rest = [], list("CAP")
        while len(rest) > 1:
            best = max(rest, key=lambda g: inner_auc(chosen + [g]))
            chosen.append(best); rest.remove(best)
        chosen += rest
        rows.append(fit_eval("d3_order_greedy", SP([GR[g] for g in chosen]), rep, k, X, y, genes, tr, te, order="".join(chosen))[0])
        print(sub, "order repeat", rep, "fold", k, "random", "".join(perm), "greedy", "".join(chosen), flush=True)
        pd.DataFrame(rows).to_csv(RES / f"final_{sub}_order_r{rep}.csv", index=False)


def mode_tuned(rep, sub):
    df, X, y, genes = load(sub)
    rows = []
    for k, (tr, te) in folds(X, y, genes, rep):
        cv = inner(X[tr], y[tr], genes[tr], rep)
        specs = {"logistic_regression_tuned": (make_pipeline(*_prep(), LogisticRegression(max_iter=2000)), {"logisticregression__C": [0.01, 0.1, 1, 10]}),
                 "linear_svm_tuned": (make_pipeline(*_prep(), LinearSVC(dual=False, max_iter=5000)), {"linearsvc__C": [0.01, 0.1, 1, 10]}),
                 "rbf_svm_tuned": (make_pipeline(*_prep(), SVC(kernel="rbf")), {"svc__C": [0.3, 1, 3, 10], "svc__gamma": ["scale", 0.01, 0.06]})}
        for name, (pipe, grid) in specs.items():
            t = time.perf_counter()
            gs = GridSearchCV(pipe, grid, cv=cv, scoring="balanced_accuracy").fit(X[tr], y[tr])
            rows.append({"variant": name, "repeat": rep, "fold": k, "chosen": str(gs.best_params_), **metric_row(y[te], gs.predict(X[te]), gs.decision_function(X[te])),
                         "fit_s": time.perf_counter() - t, **INFO})
        best, best_sc = None, -1.0
        for C, gm in itertools.product([0.3, 1.0, 3.0], [0.5, 1.0, 2.0]):
            sc = []
            for a, b in cv:
                m = SequentialProjectionSVM(MAIN_G, C=C, gamma_mult=gm, final="logreg", random_state=rep).fit(X[tr][a], y[tr][a], groups=genes[tr][a])
                sc.append(balanced_accuracy_score(y[tr][b], m.predict(X[tr][b])))
            if np.mean(sc) > best_sc:
                best, best_sc = (C, gm), float(np.mean(sc))
        rows.append(fit_eval("sp_main_tuned_C_gamma", SP(MAIN_G, C=best[0], gamma_mult=best[1]), rep, k, X, y, genes, tr, te, chosen=f"C={best[0]},gamma_mult={best[1]}")[0])
        print(sub, "tuned repeat", rep, "fold", k, "stage", best, flush=True)
        pd.DataFrame(rows).to_csv(RES / f"final_{sub}_tuned_r{rep}.csv", index=False)


def ece(y, p, bins=10):
    b = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return float(sum((b == i).mean() * abs(y[b == i].mean() - p[b == i].mean()) for i in range(bins) if (b == i).any()))


def mode_calib(rep, sub):
    df, X, y, genes = load(sub)
    rows, pooled = [], []
    for k, (tr, te) in folds(X, y, genes, rep):
        cv = inner(X[tr], y[tr], genes[tr], rep)
        probs = {}
        probs["logistic_regression"] = make_pipeline(*_prep(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        probs["linear_svm_platt"] = CalibratedClassifierCV(make_pipeline(*_prep(), LinearSVC(dual=False, max_iter=5000)), method="sigmoid", cv=cv).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        probs["rbf_svm_platt"] = CalibratedClassifierCV(make_pipeline(*_prep(), _rbf()), method="sigmoid", cv=cv).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        for name, g in (("sp_main", MAIN_G), ("sp_3stage", THREE)):
            m = SequentialProjectionSVM(g, final="logreg", random_state=rep).fit(X[tr], y[tr], groups=genes[tr])
            probs[name] = m.final_.predict_proba(m.transform(X[te]))[:, 1]
        # the brief's version: RBF-SVM final classifier g, Platt-calibrated on the out-of-fold training map z_T
        m = SequentialProjectionSVM(MAIN_G, final="rbf", keep_stage_z=True, random_state=rep).fit(X[tr], y[tr], groups=genes[tr])
        ztr = m.stage_z_train_[-1]
        zcv = list(StratifiedGroupKFold(3, shuffle=True, random_state=rep).split(ztr, y[tr], genes[tr]))
        probs["sp_main_rbf_final_platt"] = CalibratedClassifierCV(_rbf(), method="sigmoid", cv=zcv).fit(ztr, y[tr]).predict_proba(m.transform(X[te]))[:, 1]
        for name, p in probs.items():
            rows.append({"method": name, "repeat": rep, "fold": k, "brier": brier_score_loss(y[te], p), "log_loss": log_loss(y[te], np.clip(p, 1e-6, 1 - 1e-6)),
                         "ece": ece(y[te], p), "roc_auc": roc_auc_score(y[te], p), "balanced_accuracy": balanced_accuracy_score(y[te], (p >= 0.5).astype(int)), **INFO})
            pooled.append(pd.DataFrame({"method": name, "repeat": rep, "fold": k, "y": y[te], "p": p}))
        print(sub, "calib repeat", rep, "fold", k, "done", flush=True)
        pd.DataFrame(rows).to_csv(RES / f"final_{sub}_calib_r{rep}.csv", index=False)
    pd.concat(pooled).to_csv(RES / f"final_{sub}_calib_pooled_r{rep}.csv.gz", index=False, compression="gzip")


def mode_timing(rep, sub):
    df, X, y, genes = load(sub)
    k, (tr, te) = next(iter(folds(X, y, genes, rep)))
    rows = []
    for name, spec in {**{n: BASELINES[n] for n in ("logistic_regression", "linear_svm", "rbf_svm", "pca2_rbf")},
                       **{n: SPV[n] for n in ("sp_main", "sp_3stage", "d2_main_no_crossfit", "d6_1stage")}}.items():
        for trial in range(3):
            r, m = fit_eval(name, spec, rep, k, X, y, genes, tr, te)
            t = time.perf_counter(); m.predict(X[te]); r["predict_s"] = time.perf_counter() - t
            rows.append({**r, "trial": trial})
        print("timing", name, np.median([x["fit_s"] for x in rows if x["variant"] == name]), flush=True)
    pd.DataFrame(rows).to_csv(RES / f"final_{sub}_timing_r{rep}.csv", index=False)


MODES = {k[5:]: v for k, v in globals().items() if k.startswith("mode_")}

if __name__ == "__main__":
    mode, rep = sys.argv[1], int(sys.argv[2])
    MODES[mode](rep, sys.argv[3] if len(sys.argv) > 3 else "10k_seed0")
