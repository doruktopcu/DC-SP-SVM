"""Per-class precision, recall, F1 and support: linear SVM vs RBF-SVM vs SP-SVM, all 29 features.

Same protocol as scripts/classification_report.py: gene-disjoint 5-fold CV (seed 0) on the 10k
balanced subsample; every variant is predicted once by a model that never saw its gene.
SP-SVM = 3 stages, 2D map, logistic-regression final. Default hyperparameters.
Writes results/classification_report_compare.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.baselines import FULL_DIM  # noqa: E402
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402
from run_spsvm_variants import CAP, SRC, stage_indices  # noqa: E402

OUT = ROOT / "results" / "classification_report_compare.csv"
SEED = 0


def main():
    df = pd.read_csv(SRC, low_memory=False)
    y = df["y"].astype(int).to_numpy()
    genes = df["base__hugo"].to_numpy()
    X = load_features(df, CAP)
    idx = stage_indices(CAP)
    models = {
        "Linear SVM": lambda: FULL_DIM["linear_svm"][0](),
        "RBF-SVM": lambda: FULL_DIM["rbf_svm"][0](),
        "SP-SVM (2D map)": lambda: SequentialProjectionSVM(idx, final="logreg", random_state=SEED),
    }
    rows = []
    for name, make in models.items():
        pred = np.zeros(len(y), int)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, genes):
            m = make()
            m.fit(X[tr], y[tr], **({"groups": genes[tr]} if name.startswith("SP") else {}))
            pred[te] = m.predict(X[te])
        p, r, f, s = precision_recall_fscore_support(y, pred)
        for c, label in enumerate(["benign / likely benign", "pathogenic / likely pathogenic"]):
            rows.append({"model": name, "class": label, "precision": p[c], "recall": r[c], "f1": f[c], "support": int(s[c])})
        rows.append({"model": name, "class": "accuracy", "precision": np.nan, "recall": np.nan,
                     "f1": float((pred == y).mean()), "support": len(y)})
        print(name, "done", flush=True)
    res = pd.DataFrame(rows)
    for k, v in run_info().items():
        res[k] = v
    res.round(4).to_csv(OUT, index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
