"""Paired comparison of the preliminary SP-SVM against the baselines.

Both runs use the same gene-disjoint folds (StratifiedGroupKFold, 5 folds, repeats 0-2,
same labels and genes), so the 15 fold scores are paired. Wilcoxon signed-rank per
baseline and metric, Holm-corrected across the three baselines within each metric.
Caveat: folds from different repeats overlap in training data, so the tests are optimistic.
Reads results/baseline_prelim_folds.csv and results/spsvm_prelim_folds.csv.
Writes results/spsvm_vs_baselines_prelim_wilcoxon.csv.
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
KEY = ["repeat", "fold"]
BASELINES = ["rbf_svm", "linear_svm", "logistic_regression"]
METRICS = ["balanced_accuracy", "roc_auc"]


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    three = "--three-stage" in sys.argv
    tag = "spsvm_prelim3" if three else "spsvm_prelim"
    fs = "all_three" if three else "conservation+allele_frequency"
    b = pd.read_csv(RES / "baseline_prelim_folds.csv")
    b = b[(b.feature_set == fs) & (b.split == "gene_disjoint")]
    s = pd.read_csv(RES / f"{tag}_folds.csv").set_index(KEY).sort_index()
    same = b[b.method == "rbf_svm"].set_index(KEY).n_test.sort_index().equals(s.n_test)
    if not same:
        raise SystemExit("fold sizes differ: the runs are not paired")
    rows = []
    for metric in METRICS:
        part = []
        for m in BASELINES:
            base = b[b.method == m].set_index(KEY)[metric].sort_index()
            diff = s[metric] - base
            part.append({"baseline": m, "metric": metric, "n_pairs": len(diff),
                         "mean_diff_spsvm_minus_baseline": diff.mean(), "sd_diff": diff.std(),
                         "p_wilcoxon": wilcoxon(s[metric], base).pvalue})
        for row, p in zip(part, holm([r["p_wilcoxon"] for r in part])):
            row["p_holm"] = p
        rows += part
    out = pd.DataFrame(rows).round(6)
    out.to_csv(RES / ("spsvm3_vs_baselines_prelim_wilcoxon.csv" if three else "spsvm_vs_baselines_prelim_wilcoxon.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
