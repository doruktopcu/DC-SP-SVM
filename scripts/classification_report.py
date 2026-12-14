"""Classification report for SP-SVM (3 stages, 2D map, logistic-regression final) on ClinVar.

Gene-disjoint 5-fold CV (repeat 0 of the usual protocol): every variant of the 10k balanced
subsample is predicted once, by a model that never saw its gene. Prints precision, recall, F1,
accuracy, balanced accuracy, MCC and ROC-AUC (pooled, and mean over the 5 test folds).
Writes results/classification_report_spsvm.txt. Default hyperparameters, so this is the
configuration of results/nested_final_summary.csv, not a tuned model.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402
from run_spsvm_variants import CAP, SRC, stage_indices  # noqa: E402

OUT = ROOT / "results" / "classification_report_spsvm.txt"
SEED = 0


def main():
    df = pd.read_csv(SRC, low_memory=False)
    y = df["y"].astype(int).to_numpy()
    genes = df["base__hugo"].to_numpy()
    X = load_features(df, CAP)
    idx = stage_indices(CAP)
    pred, score = np.zeros(len(y), int), np.zeros(len(y))
    fold_auc = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, genes):
        m = SequentialProjectionSVM(idx, final="logreg", random_state=SEED).fit(X[tr], y[tr], groups=genes[tr])
        pred[te], score[te] = m.predict(X[te]), m.decision_function(X[te])
        fold_auc.append(roc_auc_score(y[te], score[te]))
        print("fold done", flush=True)
    names = ["benign / likely benign", "pathogenic / likely pathogenic"]
    lines = [
        "SP-SVM (3 stages, 2D map, logistic-regression final), gene-disjoint 5-fold CV, seed 0",
        f"10,000 balanced variants (5,000 per class); every variant predicted once by a model that never saw its gene",
        "software: python {python}, scikit-learn {sklearn}, numpy {numpy}, pandas {pandas}, commit {git_commit}".format(**run_info()),
        "",
        classification_report(y, pred, target_names=names, digits=4),
        f"accuracy            {accuracy_score(y, pred):.4f}",
        f"balanced accuracy   {balanced_accuracy_score(y, pred):.4f}",
        f"MCC                 {matthews_corrcoef(y, pred):.4f}",
        f"ROC-AUC (pooled)    {roc_auc_score(y, score):.4f}",
        f"ROC-AUC (per fold)  {np.mean(fold_auc):.4f} +/- {np.std(fold_auc, ddof=1):.4f}  folds: " + ", ".join(f"{a:.4f}" for a in fold_auc),
        "",
        "confusion matrix (rows = true, columns = predicted: benign, pathogenic)",
        str(confusion_matrix(y, pred)),
    ]
    text = "\n".join(lines)
    OUT.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
