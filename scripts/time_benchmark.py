"""Fit and predict time of SP-SVM vs baselines on one gene-disjoint training fold (repeat 0, fold 0).

Median of 3 timings per model, single process. Writes results/timing_benchmark.csv with the software
versions and the machine, because timings only make sense next to them.
"""
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.baselines import FULL_DIM, LOW_DIM  # noqa: E402
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402
from run_spsvm_variants import CAP, SRC, stage_indices  # noqa: E402


def cpu():
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or platform.machine()


def main():
    df = pd.read_csv(SRC, low_memory=False)
    y = df["y"].astype(int).to_numpy()
    genes = df["base__hugo"].to_numpy()
    X = load_features(df, CAP)
    idx = stage_indices(CAP)
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, genes))
    models = {
        "Linear SVM (29 feat.)": lambda: FULL_DIM["linear_svm"][0](),
        "Logistic regression (29 feat.)": lambda: FULL_DIM["logistic_regression"][0](),
        "RBF-SVM (29 feat.)": lambda: FULL_DIM["rbf_svm"][0](),
        "One-shot 2D projection + RBF": lambda: LOW_DIM["oneshot2_rbf"][0](),
        "SP-SVM, RBF final": lambda: SequentialProjectionSVM(idx, random_state=0),
        "SP-SVM, logistic final": lambda: SequentialProjectionSVM(idx, final="logreg", random_state=0),
        "SP-SVM, cross-fitting off": lambda: SequentialProjectionSVM(idx, cv=None, random_state=0),
    }
    info = run_info()
    rows = []
    for name, make in models.items():
        fits, preds = [], []
        for _ in range(3):
            m = make()
            t = time.perf_counter()
            m.fit(X[tr], y[tr], **({"groups": genes[tr]} if name.startswith("SP-SVM") else {}))
            fits.append(time.perf_counter() - t)
            t = time.perf_counter()
            m.predict(X[te])
            preds.append(time.perf_counter() - t)
        rows.append({"model": name, "fit_s": np.median(fits), "predict_s": np.median(preds), "n_train": len(tr), "n_test": len(te),
                     "cpu": cpu(), "platform": platform.platform(), **info})
        print(f"{name:34s} fit {rows[-1]['fit_s']:7.2f}s  predict {rows[-1]['predict_s']:6.3f}s", flush=True)
    res = pd.DataFrame(rows)
    res["fit_vs_linear_svm"] = res["fit_s"] / res.loc[res.model == "Linear SVM (29 feat.)", "fit_s"].iloc[0]
    res.round(4).to_csv(ROOT / "results" / "timing_benchmark.csv", index=False)
    print(res[["model", "fit_s", "predict_s", "fit_vs_linear_svm"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
