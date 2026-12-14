"""Step 6 (exploratory, design choice D6): map dimension d = 3 (and 4) vs d = 2.

Same 15 gene-disjoint folds, same three groups (C-A-P) as run_spsvm_variants.py. Each new variant
is paired with its d = 2 counterpart from results/spsvm_variants_folds.csv:
  d3_rbf, d3_logreg  vs  control (RBF final) / step1_final_logreg   (d = 2)
  d4_logreg          vs  step1_final_logreg
Writes results/spsvm_step6_folds.csv and results/spsvm_step6_summary.csv.
Exploratory: the d settings are not tuned in a nested loop.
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
FOLDS = ROOT / "results" / "spsvm_step6_folds.csv"
SUMMARY = ROOT / "results" / "spsvm_step6_summary.csv"
NEW = [("d3_rbf", {"d": 3}, "control"),
       ("d3_logreg", {"d": 3, "final": "logreg"}, "step1_final_logreg"),
       ("d4_logreg", {"d": 4, "final": "logreg"}, "step1_final_logreg")]


def mean_abs_offdiag_corr(z):
    c = np.corrcoef(z, rowvar=False)
    return float(np.abs(c[np.triu_indices_from(c, k=1)]).mean())


def main():
    df = pd.read_csv(SRC, low_memory=False)
    y = df["y"].astype(int).to_numpy()
    genes = df["base__hugo"].to_numpy()
    info = run_info()
    X = load_features(df, CAP)
    idx = stage_indices(CAP)
    rows = []
    for name, kw, _ in NEW:
        for rep in REPEATS:
            folds = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes)
            for k, (tr, te) in enumerate(folds):
                model = SequentialProjectionSVM(idx, random_state=rep, **kw).fit(X[tr], y[tr], groups=genes[tr])
                pred = model.predict(X[te])
                z = model.transform(X[te])
                rows.append({"variant": name, "d": kw["d"], "repeat": rep, "fold": k,
                             "balanced_accuracy": balanced_accuracy_score(y[te], pred),
                             "macro_f1": f1_score(y[te], pred, average="macro"),
                             "mcc": matthews_corrcoef(y[te], pred),
                             "roc_auc": roc_auc_score(y[te], model.decision_function(X[te])),
                             "mean_abs_coord_corr": mean_abs_offdiag_corr(z), **info})
            print(f"{name:10s} repeat {rep} done", flush=True)
    new = pd.DataFrame(rows)
    old = pd.read_csv(VARIANT_FOLDS)
    old = old[old.variant.isin(["control", "step1_final_logreg"])].copy()
    old["d"] = 2
    old["mean_abs_coord_corr"] = old["coord_correlation"].abs()
    folds = pd.concat([old, new], ignore_index=True)
    folds.to_csv(FOLDS, index=False)

    metrics = ["balanced_accuracy", "macro_f1", "mcc", "roc_auc", "mean_abs_coord_corr"]
    summ = folds.groupby(["variant", "d"])[metrics].agg(["mean", "std"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ = summ.reset_index()
    pairs = {n: ref for n, _, ref in NEW}
    for metric in ["roc_auc", "balanced_accuracy"]:
        p, d = [], []
        for n, ref in pairs.items():
            a = folds[folds.variant == n].set_index(["repeat", "fold"]).sort_index()[metric]
            b = folds[folds.variant == ref].set_index(["repeat", "fold"]).sort_index()[metric]
            p.append(wilcoxon(a, b).pvalue)
            d.append((a - b).mean())
        for n, pv, dv in zip(pairs, holm(p), d):
            summ.loc[summ.variant == n, f"diff_{metric}_vs_d2"] = dv
            summ.loc[summ.variant == n, f"p_holm_{metric}_vs_d2"] = pv
    summ["d2_counterpart"] = summ.variant.map(pairs)
    summ.round(6).to_csv(SUMMARY, index=False)
    show = ["variant", "d", "d2_counterpart", "balanced_accuracy_mean", "balanced_accuracy_std", "roc_auc_mean",
            "mean_abs_coord_corr_mean", "diff_roc_auc_vs_d2", "p_holm_roc_auc_vs_d2",
            "diff_balanced_accuracy_vs_d2", "p_holm_balanced_accuracy_vs_d2"]
    print(summ[show].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
