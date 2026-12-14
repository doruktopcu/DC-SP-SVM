"""Mid-report results table: every method on all three audited groups, same 15 gene-disjoint folds.

Reads:
  results/baseline_prelim_folds.csv          (logistic regression, linear SVM, RBF SVM)
  results/baselines_lowdim_prelim_folds.csv  (PCA, PLS, LDA, one-shot SVM projections; naive Bayes)
  results/spsvm_prelim3_folds.csv            (SP-SVM, pilot second coordinate)
  results/spsvm_prelim3_resid_folds.csv      (SP-SVM, residual second coordinate)
Writes results/results_table_prelim.csv and results/results_table_prelim.md.
For each SP-SVM variant: paired Wilcoxon signed-rank on balanced accuracy and ROC-AUC
against every other method, Holm-corrected across those methods.
Caveat: folds from different repeats share training data, so p-values are optimistic.
"""
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
KEY = ["repeat", "fold"]
METRICS = ["balanced_accuracy", "mcc", "roc_auc"]
LABELS = {
    "logistic_regression": ("Logistic regression", "29 (all)"),
    "linear_svm": ("Linear SVM", "29 (all)"),
    "rbf_svm": ("RBF SVM", "29 (all)"),
    "gaussian_nb": ("Gaussian naive Bayes", "29 (all)"),
    "pca3_rbf": ("PCA-3 + RBF SVM", "3"),
    "pls3_rbf": ("PLS-3 + RBF SVM", "3"),
    "pca2_rbf": ("PCA-2 + RBF SVM", "2"),
    "pls2_rbf": ("PLS-2 + RBF SVM", "2"),
    "oneshot2_rbf": ("One-shot 2D SVM projection + RBF SVM", "2"),
    "lda1_rbf": ("LDA-1 + RBF SVM", "1"),
    "sp_svm_rbf_stages_2d": ("SP-SVM, 3 stages (pilot 2nd coordinate)", "2"),
    "sp_svm_rbf_stages_2d_residual": ("SP-SVM, 3 stages (residual 2nd coordinate)", "2"),
}
SPSVM = ["sp_svm_rbf_stages_2d", "sp_svm_rbf_stages_2d_residual"]


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def load():
    b = pd.read_csv(RES / "baseline_prelim_folds.csv")
    b = b[(b.feature_set == "all_three") & (b.split == "gene_disjoint")]
    parts = [b, pd.read_csv(RES / "baselines_lowdim_prelim_folds.csv"),
             pd.read_csv(RES / "spsvm_prelim3_folds.csv"), pd.read_csv(RES / "spsvm_prelim3_resid_folds.csv")]
    keep = ["method", "repeat", "fold", "n_test", *METRICS]
    df = pd.concat([p[keep] for p in parts], ignore_index=True)
    sizes = df.groupby("method").apply(lambda g: tuple(g.sort_values(KEY).n_test)).unique()
    if len(sizes) != 1:
        raise SystemExit("methods were not run on the same folds")
    return df


def main():
    df = load()
    wide = {m: g.set_index(KEY).sort_index() for m, g in df.groupby("method")}
    rows = []
    for m in LABELS:
        g = wide[m]
        row = {"method": m, "label": LABELS[m][0], "dimension": LABELS[m][1], "n_folds": len(g)}
        for metric in METRICS:
            row[f"{metric}_mean"] = g[metric].mean()
            row[f"{metric}_std"] = g[metric].std()
        rows.append(row)
    table = pd.DataFrame(rows)
    for sp in SPSVM:
        for metric in ["balanced_accuracy", "roc_auc"]:
            others = [m for m in LABELS if m != sp]
            p = [wilcoxon(wide[sp][metric], wide[m][metric]).pvalue for m in others]
            d = [(wide[sp][metric] - wide[m][metric]).mean() for m in others]
            col = "resid" if sp.endswith("residual") else "pilot"
            for m, pv, dv in zip(others, holm(p), d):
                table.loc[table.method == m, f"diff_{metric}_vs_spsvm_{col}"] = -dv
                table.loc[table.method == m, f"p_holm_{metric}_vs_spsvm_{col}"] = pv
    table.round(6).to_csv(RES / "results_table_prelim.csv", index=False)

    lines = ["| Method | Dimension | Balanced accuracy (%) | MCC | ROC-AUC |", "|---|---|---|---|---|"]
    for _, r in table.iterrows():
        bold = "**" if r.method in SPSVM else ""
        lines.append(f"| {bold}{r.label}{bold} | {r.dimension} | {bold}{100 * r.balanced_accuracy_mean:.2f} ± {100 * r.balanced_accuracy_std:.2f}{bold} "
                     f"| {r.mcc_mean:.3f} | {r.roc_auc_mean:.3f} ± {r.roc_auc_std:.3f} |")
    (RES / "results_table_prelim.md").write_text(
        "Preliminary results: 10k balanced subsample, conservation + allele frequency + 8 audited protein predictors, "
        "5-fold gene-disjoint CV x 3 repeats (15 folds, mean ± sd), default hyperparameters, no nested CV.\n"
        "Source: results/results_table_prelim.csv (made by scripts/make_results_table.py).\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    cols = ["label"] + [c for c in table.columns if c.startswith(("diff_", "p_holm_"))]
    print(table[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
