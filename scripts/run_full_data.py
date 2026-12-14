"""Use more of the data: (1) all labelled variants for the models that scale, (2) a larger balanced subsample for all methods.

Mode "full": every labelled variant with a gene symbol (208,827), natural class ratio (29.8% positive),
  gene-disjoint 5 x 3 folds; logistic regression, linear SVM, Gaussian naive Bayes, and the two linear models with
  balanced class weights. RBF-SVM and SP-SVM are not run: their cost grows roughly with n^2.
Mode "scale": a balanced subsample of 30,000 variants (15,000 per class, seed 0, written to
  data/clinvar_base_data_s/subsample_30k_seed0.csv.gz), same protocol, all methods including SP-SVM (RBF and
  logistic final classifier). Records the fit time of every fold.
Writes results/full_data_{folds,summary}.csv and results/scale30k_{folds,summary}.csv. Default hyperparameters.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402
from run_spsvm_variants import CAP, N_SPLITS, REPEATS, holm, stage_indices  # noqa: E402

D = ROOT / "data" / "clinvar_base_data_s"
RES = ROOT / "results"


def prep():
    return [SimpleImputer(strategy="median", add_indicator=True), StandardScaler()]


def labelled():
    ext = pd.read_csv(D / "extract_groups.csv.gz", low_memory=False)
    return ext[ext["y"].isin([0, 1]) & ext["base__hugo"].notna()].reset_index(drop=True)


def evaluate(df, models, tag):
    y = df["y"].astype(int).to_numpy()
    genes = df["base__hugo"].to_numpy()
    X = load_features(df, CAP)
    idx = stage_indices(CAP)
    info = run_info()
    rows = []
    for rep in REPEATS:
        for k, (tr, te) in enumerate(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes)):
            for name, make in models.items():
                m = make(idx, rep)
                t = time.perf_counter()
                if name.startswith("sp_svm"):
                    m.fit(X[tr], y[tr], groups=genes[tr])
                else:
                    m.fit(X[tr], y[tr])
                fit_s = time.perf_counter() - t
                pred = m.predict(X[te])
                score = m.decision_function(X[te]) if hasattr(m, "decision_function") else m.predict_proba(X[te])[:, 1]
                rows.append({"method": name, "repeat": rep, "fold": k, "n_train": len(tr), "n_test": len(te), "fit_s": fit_s,
                             "balanced_accuracy": balanced_accuracy_score(y[te], pred), "macro_f1": f1_score(y[te], pred, average="macro"),
                             "mcc": matthews_corrcoef(y[te], pred), "roc_auc": roc_auc_score(y[te], score), **info})
            print(tag, "repeat", rep, "fold", k, "done", flush=True)
    f = pd.DataFrame(rows)
    f.to_csv(RES / f"{tag}_folds.csv", index=False)
    s = f.groupby("method")[["balanced_accuracy", "macro_f1", "mcc", "roc_auc", "fit_s"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.reset_index()
    return f, s


def main(mode):
    if mode == "full":
        df = labelled()
        print("labelled with gene:", len(df), "positive share", round(float(df["y"].mean()), 4), "genes", df["base__hugo"].nunique(), flush=True)
        models = {
            "logistic_regression": lambda idx, r: make_pipeline(*prep(), LogisticRegression(max_iter=2000)),
            "logistic_regression_balanced": lambda idx, r: make_pipeline(*prep(), LogisticRegression(max_iter=2000, class_weight="balanced")),
            "linear_svm": lambda idx, r: make_pipeline(*prep(), LinearSVC(C=1.0, dual=False, max_iter=5000)),
            "linear_svm_balanced": lambda idx, r: make_pipeline(*prep(), LinearSVC(C=1.0, dual=False, max_iter=5000, class_weight="balanced")),
            "gaussian_nb": lambda idx, r: make_pipeline(*prep(), GaussianNB()),
        }
        f, s = evaluate(df, models, "full_data")
        s.insert(1, "n_variants", len(df))
        s.round(6).to_csv(RES / "full_data_summary.csv", index=False)
        print(s[["method", "balanced_accuracy_mean", "balanced_accuracy_std", "mcc_mean", "roc_auc_mean", "fit_s_mean"]].round(4).to_string(index=False))
    else:
        df = labelled()
        n = 15000
        sub = pd.concat([df[df["y"] == c].sample(n=n, random_state=0) for c in (1, 0)]).sample(frac=1, random_state=0).reset_index(drop=True)
        sub.to_csv(D / "subsample_30k_seed0.csv.gz", index=False, compression="gzip")
        print("30k subsample:", len(sub), "genes", sub["base__hugo"].nunique(), flush=True)
        models = {
            "linear_svm": lambda idx, r: make_pipeline(*prep(), LinearSVC(C=1.0, dual=False, max_iter=5000)),
            "logistic_regression": lambda idx, r: make_pipeline(*prep(), LogisticRegression(max_iter=2000)),
            "rbf_svm": lambda idx, r: make_pipeline(*prep(), SVC(kernel="rbf", C=1.0, gamma="scale")),
            "sp_svm_rbf_final": lambda idx, r: SequentialProjectionSVM(idx, random_state=r),
            "sp_svm_logistic_final": lambda idx, r: SequentialProjectionSVM(idx, final="logreg", random_state=r),
        }
        f, s = evaluate(sub, models, "scale30k")
        ref = f[f.method == "sp_svm_logistic_final"].set_index(["repeat", "fold"]).sort_index()
        for metric in ["balanced_accuracy", "roc_auc"]:
            names = [m for m in s.method if m != "sp_svm_logistic_final"]
            p, d = [], []
            for m in names:
                v = f[f.method == m].set_index(["repeat", "fold"]).sort_index()
                p.append(wilcoxon(ref[metric], v[metric]).pvalue)
                d.append((ref[metric] - v[metric]).mean())
            for m, pv, dv in zip(names, holm(p), d):
                s.loc[s.method == m, f"diff_{metric}_spsvm_logistic_minus"] = dv
                s.loc[s.method == m, f"p_holm_{metric}"] = pv
        s.round(6).to_csv(RES / "scale30k_summary.csv", index=False)
        print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "full")
