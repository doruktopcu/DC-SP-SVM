"""Experiments that were still open: python scripts/run_remaining.py <mode>

Modes (all on the 10k balanced subsample, gene-disjoint 5 x 3 folds unless stated, default settings unless stated):
  pilot       pilot reproduction with the refactored estimator (WDBC and synthetic, 10 shuffle splits), plus the original pilot output
  leakage     random (non-grouped) 5 x 3 folds, to show the leakage gap; baselines and SP-SVM
  calibration Brier score, log loss and ECE of predicted probabilities; reliability data
  rfe         SVM-RFE baseline (RFE with a linear SVM to k features, then RBF-SVM)
  orth        design choices D1 and D4 with an orthogonal second coordinate (linear and RBF stages)
  indicator   D5: missing-value indicators on/off and skipping a whole missing group
  stagesize   D6: the same 29 features split into 1, 2, 3 and 6 stages
  greedy      D3: greedy group order chosen by an inner CV in every training fold
  tuned       nested tuning: C (and gamma for the RBF-SVM) of the baselines, and the stage C of SP-SVM, by inner CV
Writes results/<mode>_{folds,summary}.csv (pilot and calibration write their own files). Paired Wilcoxon tests against
the matching stored rows of results/spsvm_variants_folds.csv or results/baseline_prelim_folds.csv (same environment, same folds).
"""
import subprocess
import sys
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, f1_score, log_loss, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.baselines import FULL_DIM  # noqa: E402
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402
from run_spsvm_variants import CAP, N_SPLITS, REPEATS, SRC, holm, stage_indices  # noqa: E402

RES = ROOT / "results"
INFO = run_info()


def load_main():
    df = pd.read_csv(SRC, low_memory=False)
    return load_features(df, CAP), df["y"].astype(int).to_numpy(), df["base__hugo"].to_numpy()


def prep(indicator=True):
    return [SimpleImputer(strategy="median", add_indicator=indicator), StandardScaler()]


def score_of(m, X):
    if hasattr(m, "decision_function"):
        return m.decision_function(X)
    return m.predict_proba(X)[:, 1]


def metric_row(y, pred, score):
    return {"balanced_accuracy": balanced_accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "mcc": matthews_corrcoef(y, pred), "roc_auc": roc_auc_score(y, score)}


def splits(X, y, genes, grouped=True):
    for rep in REPEATS:
        kf = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep) if grouped else StratifiedKFold(N_SPLITS, shuffle=True, random_state=rep)
        it = kf.split(X, y, genes) if grouped else kf.split(X, y)
        for k, (tr, te) in enumerate(it):
            yield rep, k, tr, te


def stored(kind):
    """Stored reference rows (same environment): dict label -> DataFrame indexed by (repeat, fold)."""
    v = pd.read_csv(RES / "spsvm_variants_folds.csv")
    out = {"SP-SVM RBF final (control)": v[v.variant == "control"], "SP-SVM logistic final": v[v.variant == "step1_final_logreg"]}
    b = pd.read_csv(RES / "baseline_prelim_folds.csv")
    b = b[(b.split == "gene_disjoint") & (b.feature_set == "all_three")]
    for m in ["logistic_regression", "linear_svm", "rbf_svm"]:
        out[m] = b[b.method == m]
    return {k: d.set_index(["repeat", "fold"]).sort_index() for k, d in out.items()}


def summarise(tag, folds, refs):
    """refs: dict variant -> stored reference label. Writes results/<tag>_{folds,summary}.csv."""
    folds.to_csv(RES / f"{tag}_folds.csv", index=False)
    cols = [c for c in ["balanced_accuracy", "macro_f1", "mcc", "roc_auc", "coord_correlation", "fit_s"] if c in folds.columns]
    s = folds.groupby("variant")[cols].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.reset_index()
    st = stored(tag)
    for metric in ["balanced_accuracy", "roc_auc"]:
        pv, dv, names = [], [], []
        for name, ref in refs.items():
            v = folds[folds.variant == name].set_index(["repeat", "fold"]).sort_index()
            r = st[ref]
            if len(v) != len(r):
                continue
            pv.append(wilcoxon(v[metric], r[metric]).pvalue)
            dv.append((v[metric] - r[metric]).mean())
            names.append(name)
        for n, p, d in zip(names, holm(pv), dv):
            s.loc[s.variant == n, f"diff_{metric}_vs_ref"] = d
            s.loc[s.variant == n, f"p_holm_{metric}_vs_ref"] = p
    s["reference"] = s.variant.map(refs)
    s.round(6).to_csv(RES / f"{tag}_summary.csv", index=False)
    show = ["variant", "balanced_accuracy_mean", "balanced_accuracy_std", "roc_auc_mean"] + [c for c in s.columns if c.startswith(("diff_", "p_holm", "coord"))]
    print(s[[c for c in show if c in s.columns]].round(4).to_string(index=False))
    return s


def run_variants(tag, variants, refs, grouped=True):
    """variants: name -> (kind, factory(idx, rep)); kind 'sp' models take groups in fit."""
    X, y, genes = load_main()
    idx = stage_indices(CAP)
    rows = []
    for rep, k, tr, te in splits(X, y, genes, grouped):
        for name, (kind, make) in variants.items():
            m = make(idx, rep)
            if kind == "sp":
                m.fit(X[tr], y[tr], groups=genes[tr] if grouped else None)
            else:
                m.fit(X[tr], y[tr])
            pred = m.predict(X[te])
            row = {"variant": name, "repeat": rep, "fold": k, **metric_row(y[te], pred, score_of(m, X[te])), **INFO}
            if kind == "sp":
                z = m.transform(X[te])
                row["coord_correlation"] = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
            rows.append(row)
        print(tag, "repeat", rep, "fold", k, "done", flush=True)
    return summarise(tag, pd.DataFrame(rows), refs)


def sp(**kw):
    return ("sp", lambda idx, rep: SequentialProjectionSVM(idx, random_state=rep, **kw))


# ------------------------------------------------------------------ modes
def mode_pilot():
    sys.path.insert(0, str(ROOT / "pilot"))
    from sklearn.datasets import load_breast_cancer, make_classification
    from sklearn.model_selection import StratifiedShuffleSplit
    from spsvm_pilot import OneShot, Reduce
    out = subprocess.run([sys.executable, "spsvm_pilot.py"], cwd=ROOT / "pilot", capture_output=True, text=True).stdout
    out2 = subprocess.run([sys.executable, "spsvm_pilot_kernel.py"], cwd=ROOT / "pilot", capture_output=True, text=True).stdout
    (RES / "pilot_original_output.txt").write_text("== spsvm_pilot.py\n" + out + "\n== spsvm_pilot_kernel.py\n" + out2)
    print(out2)

    def data():
        X, y = load_breast_cancer(return_X_y=True)
        yield "WDBC (30 feats)", X, y
        X, y = make_classification(n_samples=1500, n_features=150, n_informative=20, n_redundant=30, n_clusters_per_class=3, class_sep=1.0, flip_y=0.02, random_state=0)
        yield "Synthetic (150 feats)", X, y

    rows = []
    for name, X, y in data():
        groups = [list(range(i, min(i + 10, X.shape[1]))) for i in range(0, X.shape[1], 10)]
        models = {"Linear SVM, all features": lambda: LinearSVC(dual=False, max_iter=5000), "RBF SVM, all features": lambda: SVC(gamma="scale"),
                  "PCA-2 + RBF SVM": lambda: Reduce("pca"), "PLS-2 + RBF SVM": lambda: Reduce("pls"),
                  "SP-SVM (refactored), linear stages, 2D": lambda: SequentialProjectionSVM(groups, stage_kernel="linear", second_coord="orth", random_state=0),
                  "SP-SVM (refactored), kernel stages, 2D": lambda: SequentialProjectionSVM(groups, random_state=0)}
        for sp_i, (tr, te) in enumerate(StratifiedShuffleSplit(10, test_size=0.3, random_state=1).split(X, y)):
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            for k, f in models.items():
                m = f().fit(Xtr, y[tr])
                rows.append({"dataset": name, "method": k, "split": sp_i, "balanced_accuracy": balanced_accuracy_score(y[te], m.predict(Xte)), **INFO})
        print(name, "done", flush=True)
    f = pd.DataFrame(rows)
    f.to_csv(RES / "pilot_reproduction_folds.csv", index=False)
    s = f.groupby(["dataset", "method"])["balanced_accuracy"].agg(["mean", "std"]).reset_index()
    s.round(6).to_csv(RES / "pilot_reproduction_summary.csv", index=False)
    print(s.assign(mean=100 * s["mean"], std=100 * s["std"]).round(2).to_string(index=False))


def mode_leakage():
    v = {"linear_svm": ("base", lambda idx, rep: FULL_DIM["linear_svm"][0]()), "logistic_regression": ("base", lambda idx, rep: FULL_DIM["logistic_regression"][0]()),
         "rbf_svm": ("base", lambda idx, rep: FULL_DIM["rbf_svm"][0]()), "sp_svm_rbf_final": sp(), "sp_svm_logistic_final": sp(final="logreg")}
    run_variants("random_split", v, {}, grouped=False)


def mode_rfe():
    def rfe(k):
        return ("base", lambda idx, rep: make_pipeline(*prep(), RFE(LinearSVC(C=1.0, dual=False, max_iter=5000), n_features_to_select=k, step=1), SVC(kernel="rbf", C=1.0, gamma="scale")))
    v = {f"svm_rfe_{k}_features": rfe(k) for k in (2, 3, 10, 20)}
    run_variants("svm_rfe", v, {})


def mode_orth():
    v = {"orth_rbf_stages_rbf_final": sp(second_coord="orth"), "orth_rbf_stages_logistic_final": sp(second_coord="orth", final="logreg"),
         "linear_stages_orth_rbf_final": sp(stage_kernel="linear", second_coord="orth"), "linear_stages_orth_logistic_final": sp(stage_kernel="linear", second_coord="orth", final="logreg")}
    refs = {"orth_rbf_stages_rbf_final": "SP-SVM RBF final (control)", "orth_rbf_stages_logistic_final": "SP-SVM logistic final",
            "linear_stages_orth_rbf_final": "SP-SVM RBF final (control)", "linear_stages_orth_logistic_final": "SP-SVM logistic final"}
    run_variants("orth", v, refs)


def mode_indicator():
    v = {"sp_logistic_no_indicator": sp(final="logreg", add_indicator=False), "sp_logistic_skip_missing_group": sp(final="logreg", missing="skip"),
         "sp_logistic_skip_no_indicator": sp(final="logreg", missing="skip", add_indicator=False),
         "logistic_regression_no_indicator": ("base", lambda idx, rep: make_pipeline(*prep(False), LogisticRegression(max_iter=2000))),
         "rbf_svm_no_indicator": ("base", lambda idx, rep: make_pipeline(*prep(False), SVC(kernel="rbf", C=1.0, gamma="scale")))}
    refs = {"sp_logistic_no_indicator": "SP-SVM logistic final", "sp_logistic_skip_missing_group": "SP-SVM logistic final", "sp_logistic_skip_no_indicator": "SP-SVM logistic final",
            "logistic_regression_no_indicator": "logistic_regression", "rbf_svm_no_indicator": "rbf_svm"}
    X, y, genes = load_main()
    print("variants with the whole group missing: conservation %.3f allele frequency %.3f protein %.3f" % tuple(
        float(np.isnan(X[:, i]).all(axis=1).mean()) for i in ([0, 1, 2, 3, 4, 5, 6, 7, 8], list(range(9, 21)), list(range(21, 29)))))
    run_variants("indicator", v, refs)


def mode_stagesize():
    c, a, p = list(range(0, 9)), list(range(9, 21)), list(range(21, 29))
    parts = {"1_stage_all_29": [c + a + p], "2_stages_CA_P": [c + a, p], "2_stages_C_AP": [c, a + p], "3_stages_C_A_P": [c, a, p],
             "6_stages_halves": [c[:4], c[4:], a[:6], a[6:], p[:4], p[4:]]}
    v = {k: ("sp", (lambda g: (lambda idx, rep: SequentialProjectionSVM(g, final="logreg", random_state=rep)))(g)) for k, g in parts.items()}
    refs = {"3_stages_C_A_P": "SP-SVM logistic final"}
    run_variants("stagesize", v, refs)


def mode_greedy():
    X, y, genes = load_main()
    groups = {"C": list(range(0, 9)), "A": list(range(9, 21)), "P": list(range(21, 29))}
    rows = []
    for rep, k, tr, te in splits(X, y, genes):
        inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=rep).split(X[tr], y[tr], genes[tr]))

        def inner_auc(order):
            cols = [groups[g] for g in order]
            aucs = []
            for itr, ite in inner:
                m = SequentialProjectionSVM(cols, final="logreg", random_state=rep).fit(X[tr][itr], y[tr][itr], groups=genes[tr][itr])
                aucs.append(roc_auc_score(y[tr][ite], m.decision_function(X[tr][ite])))
            return float(np.mean(aucs))

        chosen, rest = [], list(groups)
        while len(rest) > 1:
            best = max(rest, key=lambda g: inner_auc(chosen + [g]))
            chosen.append(best)
            rest.remove(best)
        chosen += rest
        m = SequentialProjectionSVM([groups[g] for g in chosen], final="logreg", random_state=rep).fit(X[tr], y[tr], groups=genes[tr])
        z = m.transform(X[te])
        rows.append({"variant": "greedy_order_logistic_final", "order": "-".join(chosen), "repeat": rep, "fold": k, **metric_row(y[te], m.predict(X[te]), m.decision_function(X[te])),
                     "coord_correlation": float(np.corrcoef(z[:, 0], z[:, 1])[0, 1]), **INFO})
        print("greedy", rep, k, "-".join(chosen), flush=True)
    f = pd.DataFrame(rows)
    s = summarise("greedy_order", f, {"greedy_order_logistic_final": "SP-SVM logistic final"})
    print(f.order.value_counts().to_string())


def mode_tuned():
    X, y, genes = load_main()
    idx = stage_indices(CAP)
    rows = []

    def inner_cv(genes_tr, rep):
        return StratifiedGroupKFold(3, shuffle=True, random_state=rep)

    for rep, k, tr, te in splits(X, y, genes):
        cv = list(inner_cv(None, rep).split(X[tr], y[tr], genes[tr]))
        specs = {
            "logistic_regression_tuned": (make_pipeline(*prep(), LogisticRegression(max_iter=2000)), {"logisticregression__C": [0.01, 0.1, 1, 10]}),
            "linear_svm_tuned": (make_pipeline(*prep(), LinearSVC(dual=False, max_iter=5000)), {"linearsvc__C": [0.01, 0.1, 1, 10]}),
            "rbf_svm_tuned": (make_pipeline(*prep(), SVC(kernel="rbf")), {"svc__C": [0.3, 1, 3, 10], "svc__gamma": ["scale", 0.01, 0.06]}),
        }
        for name, (pipe, grid) in specs.items():
            gs = GridSearchCV(pipe, grid, cv=cv, scoring="balanced_accuracy").fit(X[tr], y[tr])
            rows.append({"variant": name, "chosen": str(gs.best_params_), "repeat": rep, "fold": k, **metric_row(y[te], gs.predict(X[te]), gs.decision_function(X[te])), **INFO})
        # SP-SVM: stage C by inner CV (final classifier logistic regression)
        best_c, best = None, -1.0
        for C in [0.3, 1.0, 3.0, 10.0]:
            sc = []
            for itr, ite in cv:
                m = SequentialProjectionSVM(idx, C=C, final="logreg", random_state=rep).fit(X[tr][itr], y[tr][itr], groups=genes[tr][itr])
                sc.append(balanced_accuracy_score(y[tr][ite], m.predict(X[tr][ite])))
            if np.mean(sc) > best:
                best, best_c = float(np.mean(sc)), C
        m = SequentialProjectionSVM(idx, C=best_c, final="logreg", random_state=rep).fit(X[tr], y[tr], groups=genes[tr])
        z = m.transform(X[te])
        rows.append({"variant": "sp_svm_logistic_final_tuned_C", "chosen": f"C={best_c}", "repeat": rep, "fold": k, **metric_row(y[te], m.predict(X[te]), m.decision_function(X[te])),
                     "coord_correlation": float(np.corrcoef(z[:, 0], z[:, 1])[0, 1]), **INFO})
        print("tuned", rep, k, "stage C", best_c, flush=True)
    f = pd.DataFrame(rows)
    refs = {"logistic_regression_tuned": "logistic_regression", "linear_svm_tuned": "linear_svm", "rbf_svm_tuned": "rbf_svm", "sp_svm_logistic_final_tuned_C": "SP-SVM logistic final"}
    s = summarise("tuned", f, refs)
    print(f.groupby("variant")["chosen"].value_counts().to_string())


def mode_calibration():
    from sklearn.calibration import CalibratedClassifierCV
    X, y, genes = load_main()
    idx = stage_indices(CAP)
    rows, pooled = [], []

    def ece(y_true, p, bins=10):
        edges = np.linspace(0, 1, bins + 1)
        b = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
        return float(sum((b == i).mean() * abs(y_true[b == i].mean() - p[b == i].mean()) for i in range(bins) if (b == i).any()))

    for rep, k, tr, te in splits(X, y, genes):
        cvg = list(StratifiedGroupKFold(3, shuffle=True, random_state=rep).split(X[tr], y[tr], genes[tr]))
        models = {
            "logistic_regression": make_pipeline(*prep(), LogisticRegression(max_iter=2000)),
            "linear_svm_platt": CalibratedClassifierCV(make_pipeline(*prep(), LinearSVC(dual=False, max_iter=5000)), method="sigmoid", cv=cvg),
            "rbf_svm_platt": CalibratedClassifierCV(make_pipeline(*prep(), SVC(kernel="rbf", C=1.0, gamma="scale")), method="sigmoid", cv=cvg),
            "rbf_svm_uncalibrated_sigmoid_of_score": None,
        }
        for name, m in models.items():
            if m is None:
                continue
            m.fit(X[tr], y[tr])
            p = m.predict_proba(X[te])[:, 1]
            rows.append({"method": name, "repeat": rep, "fold": k, "brier": brier_score_loss(y[te], p), "log_loss": log_loss(y[te], np.clip(p, 1e-6, 1 - 1e-6)), "ece": ece(y[te], p), "roc_auc": roc_auc_score(y[te], p), **INFO})
            pooled.append(pd.DataFrame({"method": name, "y": y[te], "p": p}))
        sp_m = SequentialProjectionSVM(idx, final="logreg", random_state=rep).fit(X[tr], y[tr], groups=genes[tr])
        p = sp_m.final_.predict_proba(sp_m.transform(X[te]))[:, 1]
        rows.append({"method": "sp_svm_logistic_final", "repeat": rep, "fold": k, "brier": brier_score_loss(y[te], p), "log_loss": log_loss(y[te], np.clip(p, 1e-6, 1 - 1e-6)), "ece": ece(y[te], p), "roc_auc": roc_auc_score(y[te], p), **INFO})
        pooled.append(pd.DataFrame({"method": "sp_svm_logistic_final", "y": y[te], "p": p}))
        print("calibration", rep, k, "done", flush=True)
    f = pd.DataFrame(rows)
    f.to_csv(RES / "calibration_folds.csv", index=False)
    s = f.groupby("method")[["brier", "log_loss", "ece", "roc_auc"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.reset_index().round(6).to_csv(RES / "calibration_summary.csv", index=False)
    pd.concat(pooled).to_csv(RES / "calibration_pooled_predictions.csv.gz", index=False, compression="gzip")
    print(s.round(4).to_string())



def mode_partition():
    """Nested choice of the stage partition: inner 3-fold CV (balanced accuracy) over five ways to split the 29 features into stages."""
    X, y, genes = load_main()
    c, a, pr = list(range(0, 9)), list(range(9, 21)), list(range(21, 29))
    parts = {"1_stage_all_29": [c + a + pr], "2_stages_CA_P": [c + a, pr], "2_stages_C_AP": [c, a + pr], "3_stages_C_A_P": [c, a, pr],
             "6_stages_halves": [c[:4], c[4:], a[:6], a[6:], pr[:4], pr[4:]]}
    rows = []
    for rep, k, tr, te in splits(X, y, genes):
        inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=rep).split(X[tr], y[tr], genes[tr]))
        scores = {}
        for name, g in parts.items():
            sc = []
            for itr, ite in inner:
                m = SequentialProjectionSVM(g, final="logreg", random_state=rep).fit(X[tr][itr], y[tr][itr], groups=genes[tr][itr])
                sc.append(balanced_accuracy_score(y[tr][ite], m.predict(X[tr][ite])))
            scores[name] = float(np.mean(sc))
        best = max(scores, key=scores.get)
        m = SequentialProjectionSVM(parts[best], final="logreg", random_state=rep).fit(X[tr], y[tr], groups=genes[tr])
        z = m.transform(X[te])
        rows.append({"variant": "nested_partition_logistic_final", "chosen": best, "repeat": rep, "fold": k, **metric_row(y[te], m.predict(X[te]), m.decision_function(X[te])),
                     "coord_correlation": float(np.corrcoef(z[:, 0], z[:, 1])[0, 1]), **INFO})
        print("partition", rep, k, best, flush=True)
    f = pd.DataFrame(rows)
    s = summarise("partition_nested", f, {"nested_partition_logistic_final": "SP-SVM logistic final"})
    st = stored("x")
    for ref in ["rbf_svm", "logistic_regression"]:
        r = st[ref]; v = f.set_index(["repeat", "fold"]).sort_index()
        print("vs", ref, "dBA %.4f p %.4f | dAUC %.4f p %.4f" % ((v.balanced_accuracy - r.balanced_accuracy).mean(), wilcoxon(v.balanced_accuracy, r.balanced_accuracy).pvalue,
                                                              (v.roc_auc - r.roc_auc).mean(), wilcoxon(v.roc_auc, r.roc_auc).pvalue))
    print(f.chosen.value_counts().to_string())


def mode_pilotcheck():
    """Why the refactored linear-stage SP-SVM differs from the pilot on the synthetic data: cross-fitting on or off."""
    from sklearn.datasets import make_classification
    from sklearn.model_selection import StratifiedShuffleSplit
    X, y = make_classification(n_samples=1500, n_features=150, n_informative=20, n_redundant=30, n_clusters_per_class=3, class_sep=1.0, flip_y=0.02, random_state=0)
    groups = [list(range(i, min(i + 10, 150))) for i in range(0, 150, 10)]
    rows = []
    for sp_i, (tr, te) in enumerate(StratifiedShuffleSplit(10, test_size=0.3, random_state=1).split(X, y)):
        sc = StandardScaler().fit(X[tr])
        a, b = sc.transform(X[tr]), sc.transform(X[te])
        for name, cv in [("linear stages, orthogonal 2nd axis, cross-fitting off", None), ("linear stages, orthogonal 2nd axis, cross-fitting on", 5)]:
            m = SequentialProjectionSVM(groups, stage_kernel="linear", second_coord="orth", cv=cv, random_state=0).fit(a, y[tr])
            rows.append({"method": name, "split": sp_i, "balanced_accuracy": balanced_accuracy_score(y[te], m.predict(b)), **INFO})
    f = pd.DataFrame(rows)
    f.to_csv(RES / "pilot_linear_crossfit_check_folds.csv", index=False)
    s = f.groupby("method")["balanced_accuracy"].agg(["mean", "std"]).reset_index()
    s.round(6).to_csv(RES / "pilot_linear_crossfit_check_summary.csv", index=False)
    print(s.assign(mean=100 * s["mean"], std=100 * s["std"]).round(2).to_string(index=False))

MODES = {k[5:]: v for k, v in globals().items() if k.startswith("mode_")}

if __name__ == "__main__":
    MODES[sys.argv[1]]()
