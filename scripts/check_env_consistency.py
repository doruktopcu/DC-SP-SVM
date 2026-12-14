"""Do results change between the two software environments used in this project?

Early runs (baselines, step 1-4 variants) logged Python 3.12.1 / scikit-learn 1.6.0 / numpy 1.26.4 /
pandas 2.2.3. Later runs (nested CV, step 5-6, classification reports, timing) ran under
Python 3.11.9 / scikit-learn 1.8.0 / numpy 2.4.3 / pandas 3.0.1. Several comparisons pair rows from both.
This script refits two reference SP-SVM configurations on the same 15 gene-disjoint folds in the
CURRENT environment and compares fold by fold with the stored rows in results/spsvm_variants_folds.csv.
Writes results/env_consistency.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402
from run_spsvm_variants import CAP, N_SPLITS, REPEATS, SRC, stage_indices  # noqa: E402

CONFIGS = {"control": {}, "step1_final_logreg": {"final": "logreg"}}


def main():
    df = pd.read_csv(SRC, low_memory=False)
    y = df["y"].astype(int).to_numpy()
    genes = df["base__hugo"].to_numpy()
    X = load_features(df, CAP)
    idx = stage_indices(CAP)
    old = pd.read_csv(ROOT / "results" / "spsvm_variants_folds.csv").set_index(["variant", "repeat", "fold"])
    info = run_info()
    rows = []
    for name, kw in CONFIGS.items():
        for rep in REPEATS:
            for k, (tr, te) in enumerate(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes)):
                m = SequentialProjectionSVM(idx, random_state=rep, **kw).fit(X[tr], y[tr], groups=genes[tr])
                ba = balanced_accuracy_score(y[te], m.predict(X[te]))
                auc = roc_auc_score(y[te], m.decision_function(X[te]))
                o = old.loc[(name, rep, k)]
                rows.append({"variant": name, "repeat": rep, "fold": k, "ba_new": ba, "ba_stored": o["balanced_accuracy"],
                             "auc_new": auc, "auc_stored": o["roc_auc"]})
            print(name, "repeat", rep, "done", flush=True)
    r = pd.DataFrame(rows)
    r["ba_diff"] = r["ba_new"] - r["ba_stored"]
    r["auc_diff"] = r["auc_new"] - r["auc_stored"]
    r.to_csv(ROOT / "results" / "env_consistency.csv", index=False)
    print("current env:", info["python"], info["sklearn"], info["numpy"], info["pandas"])
    print(r.groupby("variant")[["ba_diff", "auc_diff"]].agg(lambda s: pd.Series({"mean": s.mean(), "max_abs": s.abs().max()})).round(6).to_string())
    print("folds with identical BA:", int((r["ba_diff"].abs() < 1e-12).sum()), "of", len(r))


if __name__ == "__main__":
    main()
