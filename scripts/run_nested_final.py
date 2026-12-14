"""Nested CV for the final classifier (confirms step 1 before it is reported).

Outer loop: the same 15 gene-disjoint folds as run_spsvm_variants.py (test folds never used for choices).
Inner loop: inside each outer training fold, 3 gene-grouped folds score two candidate finals
(logistic regression; RBF SVM with C = 1) by mean inner ROC-AUC. The winner is refit on the whole
outer training fold and scored on the outer test fold.
Writes results/nested_final_folds.csv and results/nested_final_summary.csv. Fixed-final rows are
reused from results/spsvm_variants_folds.csv (control = RBF final, step1_final_logreg = logreg final).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402
from run_spsvm_variants import CAP, REPEATS, N_SPLITS, SRC, holm, stage_indices  # noqa: E402

VARIANT_FOLDS = ROOT / "results" / "spsvm_variants_folds.csv"
FOLDS = ROOT / "results" / "nested_final_folds.csv"
SUMMARY = ROOT / "results" / "nested_final_summary.csv"
CANDIDATES = {"logreg": {"final": "logreg"}, "rbf_C1": {"final": "rbf"}}


def make(kw, rep):
    return SequentialProjectionSVM(stage_indices(CAP), random_state=rep, **kw)


def main():
    df = pd.read_csv(SRC, low_memory=False)
    y = df["y"].astype(int).to_numpy()
    genes = df["base__hugo"].to_numpy()
    X = load_features(df, CAP)
    info = run_info()
    rows = []
    for rep in REPEATS:
        outer = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes)
        for k, (tr, te) in enumerate(outer):
            inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=rep).split(X[tr], y[tr], genes[tr]))
            scores = {}
            for name, kw in CANDIDATES.items():
                aucs = []
                for itr, ite in inner:
                    m = make(kw, rep).fit(X[tr][itr], y[tr][itr], groups=genes[tr][itr])
                    aucs.append(roc_auc_score(y[tr][ite], m.decision_function(X[tr][ite])))
                scores[name] = float(np.mean(aucs))
            chosen = max(scores, key=scores.get)
            m = make(CANDIDATES[chosen], rep).fit(X[tr], y[tr], groups=genes[tr])
            pred = m.predict(X[te])
            rows.append({"variant": "nested_final", "chosen": chosen, "repeat": rep, "fold": k,
                         "inner_auc_logreg": scores["logreg"], "inner_auc_rbf_C1": scores["rbf_C1"],
                         "balanced_accuracy": balanced_accuracy_score(y[te], pred),
                         "macro_f1": f1_score(y[te], pred, average="macro"),
                         "mcc": matthews_corrcoef(y[te], pred),
                         "roc_auc": roc_auc_score(y[te], m.decision_function(X[te])), **info})
            print(f"repeat {rep} fold {k}: chose {chosen}", flush=True)
    new = pd.DataFrame(rows)
    old = pd.read_csv(VARIANT_FOLDS)
    old = old[old.variant.isin(["control", "step1_final_logreg"])].copy()
    old["chosen"] = old.variant.map({"control": "rbf_C1", "step1_final_logreg": "logreg"})
    old["variant"] = old.variant.map({"control": "fixed_rbf_final", "step1_final_logreg": "fixed_logreg_final"})
    folds = pd.concat([old, new], ignore_index=True)
    folds.to_csv(FOLDS, index=False)

    print("nested choice counts:", new.chosen.value_counts().to_dict())
    metrics = ["balanced_accuracy", "macro_f1", "mcc", "roc_auc"]
    summ = folds.groupby("variant")[metrics].agg(["mean", "std"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ = summ.reset_index()
    ref = folds[folds.variant == "fixed_rbf_final"].set_index(["repeat", "fold"]).sort_index()
    names = ["nested_final", "fixed_logreg_final"]
    for metric in ["roc_auc", "balanced_accuracy"]:
        p, d = [], []
        for n in names:
            v = folds[folds.variant == n].set_index(["repeat", "fold"]).sort_index()
            p.append(wilcoxon(v[metric], ref[metric]).pvalue)
            d.append((v[metric] - ref[metric]).mean())
        for n, pv, dv in zip(names, holm(p), d):
            summ.loc[summ.variant == n, f"diff_{metric}_vs_fixed_rbf"] = dv
            summ.loc[summ.variant == n, f"p_holm_{metric}_vs_fixed_rbf"] = pv
    summ.round(6).to_csv(SUMMARY, index=False)
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
