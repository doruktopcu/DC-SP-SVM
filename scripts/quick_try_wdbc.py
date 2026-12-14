"""Quick try on a second tabular dataset: Wisconsin breast cancer (WDBC), bundled with scikit-learn.

Natural feature groups: mean (cols 0-9), standard error (10-19), worst (20-29).
Stratified 5-fold CV x 3 repeats (no gene column exists, so no gene-disjoint split).
Exploratory: default hyperparameters, no nested CV. Not comparable to the ClinVar numbers.
Writes results/quick_try_wdbc.csv (one row per method, repeat and fold).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from run_baselines_prelim import run_info  # noqa: E402

OUT = ROOT / "results" / "quick_try_wdbc.csv"
GROUPS = [list(range(0, 10)), list(range(10, 20)), list(range(20, 30))]


def main():
    X, y = load_breast_cancer(return_X_y=True)
    rows = []
    for rep in range(3):
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y)):
            models = {
                "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                "rbf_svm": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale")),
            }
            for name, m in models.items():
                m.fit(X[tr], y[tr])
                rows.append({"method": name, "repeat": rep, "fold": k,
                             "balanced_accuracy": balanced_accuracy_score(y[te], m.predict(X[te])),
                             "roc_auc": roc_auc_score(y[te], m.decision_function(X[te]) if hasattr(m, "decision_function") else m.predict_proba(X[te])[:, 1])})
            sp = SequentialProjectionSVM(GROUPS, cv=5, random_state=rep).fit(X[tr], y[tr])
            rows.append({"method": "sp_svm_3stage_2d", "repeat": rep, "fold": k,
                         "balanced_accuracy": balanced_accuracy_score(y[te], sp.predict(X[te])),
                         "roc_auc": roc_auc_score(y[te], sp.decision_function(X[te]))})
            sl = SequentialProjectionSVM(GROUPS, cv=5, final="logreg", random_state=rep).fit(X[tr], y[tr])
            rows.append({"method": "sp_svm_3stage_2d_logreg_final", "repeat": rep, "fold": k,
                         "balanced_accuracy": balanced_accuracy_score(y[te], sl.predict(X[te])),
                         "roc_auc": roc_auc_score(y[te], sl.decision_function(X[te]))})
    df = pd.DataFrame(rows)
    for k, v in run_info().items():
        df[k] = v
    df.to_csv(OUT, index=False)
    summ = df.groupby("method")[["balanced_accuracy", "roc_auc"]].agg(["mean", "std"]).round(4)
    print(summ.to_string())


if __name__ == "__main__":
    main()
