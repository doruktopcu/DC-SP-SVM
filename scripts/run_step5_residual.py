"""Step 5 (exploratory): residual second coordinate, with and without the logistic-regression final.

Reuses the 15 gene-disjoint folds of run_spsvm_variants.py (same seeds, same genes).
Control and logreg rows are taken from results/spsvm_variants_folds.csv, so they are not refit.
Writes results/spsvm_step5_folds.csv and results/spsvm_step5_summary.csv.
Exploratory: settings chosen here still need nested CV before they are reported as results.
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
FOLDS = ROOT / "results" / "spsvm_step5_folds.csv"
SUMMARY = ROOT / "results" / "spsvm_step5_summary.csv"
NEW = [("step5_residual_rbf", {"second_coord": "residual"}),
       ("step5_residual_logreg", {"second_coord": "residual", "final": "logreg"})]


def main():
    df = pd.read_csv(SRC, low_memory=False)
    y = df["y"].astype(int).to_numpy()
    genes = df["base__hugo"].to_numpy()
    info = run_info()
    X = load_features(df, CAP)
    idx = stage_indices(CAP)
    rows = []
    for name, kw in NEW:
        for rep in REPEATS:
            folds = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes)
            for k, (tr, te) in enumerate(folds):
                model = SequentialProjectionSVM(idx, random_state=rep, **kw).fit(X[tr], y[tr], groups=genes[tr])
                pred = model.predict(X[te])
                z = model.transform(X[te])
                rows.append({"variant": name, "order": "C-A-P", "repeat": rep, "fold": k,
                             "balanced_accuracy": balanced_accuracy_score(y[te], pred),
                             "macro_f1": f1_score(y[te], pred, average="macro"),
                             "mcc": matthews_corrcoef(y[te], pred),
                             "roc_auc": roc_auc_score(y[te], model.decision_function(X[te])),
                             "coord_correlation": float(np.corrcoef(z[:, 0], z[:, 1])[0, 1]), **info})
            print(f"{name:24s} repeat {rep} done", flush=True)
    new = pd.DataFrame(rows)
    old = pd.read_csv(VARIANT_FOLDS)
    old = old[old.variant.isin(["control", "step1_final_logreg"])]
    folds = pd.concat([old, new], ignore_index=True)
    folds.to_csv(FOLDS, index=False)

    metrics = ["balanced_accuracy", "macro_f1", "mcc", "roc_auc", "coord_correlation"]
    summ = folds.groupby(["variant", "order"])[metrics].agg(["mean", "std"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ = summ.reset_index()
    ctrl = folds[folds.variant == "control"].set_index(["repeat", "fold"]).sort_index()
    names = [n for n in summ.variant if n != "control"]
    for metric in ["roc_auc", "balanced_accuracy"]:
        p, d = [], []
        for n in names:
            v = folds[folds.variant == n].set_index(["repeat", "fold"]).sort_index()
            p.append(wilcoxon(v[metric], ctrl[metric]).pvalue)
            d.append((v[metric] - ctrl[metric]).mean())
        for n, pv, dv in zip(names, holm(p), d):
            summ.loc[summ.variant == n, f"diff_{metric}_vs_control"] = dv
            summ.loc[summ.variant == n, f"p_holm_{metric}_vs_control"] = pv
    summ.round(6).to_csv(SUMMARY, index=False)
    show = ["variant", "balanced_accuracy_mean", "balanced_accuracy_std", "roc_auc_mean", "coord_correlation_mean",
            "diff_roc_auc_vs_control", "p_holm_roc_auc_vs_control", "diff_balanced_accuracy_vs_control", "p_holm_balanced_accuracy_vs_control"]
    print(summ[[c for c in show if c in summ.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
