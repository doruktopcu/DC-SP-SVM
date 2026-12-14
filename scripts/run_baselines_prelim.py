"""Preliminary baselines on the balanced 10k subsample (mid-report).

Preliminary: default hyperparameters, no nested CV. Only audited feature groups are used
(conservation, allele frequency, tier-A protein predictors; see results/feature_audit.md).
Reads data/clinvar_base_data_s/subsample_10k_seed0.csv.gz (unchanged).
Writes results/baseline_prelim_folds.csv (one row per method, feature set, split, repeat, fold)
and results/baseline_prelim_summary.csv (mean and sd over folds and repeats).
"""
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spsvm.feature_groups import AF_EPS, GROUPS, LOG1P_COLUMNS, LOG_AF_COLUMNS  # noqa: E402

SRC = ROOT / "data" / "clinvar_base_data_s" / "subsample_10k_seed0.csv.gz"
FOLDS = ROOT / "results" / "baseline_prelim_folds.csv"
SUMMARY = ROOT / "results" / "baseline_prelim_summary.csv"
REPEATS = [0, 1, 2]
N_SPLITS = 5

FEATURE_SETS = {
    "conservation": ["conservation"],
    "allele_frequency": ["allele_frequency"],
    "conservation+allele_frequency": ["conservation", "allele_frequency"],
    "protein_predictors": ["protein_predictors"],
    "all_three": ["conservation", "allele_frequency", "protein_predictors"],
}
MODELS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=2000),
    "linear_svm": lambda: LinearSVC(C=1.0, dual=False, max_iter=5000),
    "rbf_svm": lambda: SVC(kernel="rbf", C=1.0, gamma="scale"),
}


def run_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], cwd=ROOT) != 0
        untracked = bool(subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "scripts", "src"], cwd=ROOT, text=True).strip())
        commit += "+uncommitted" if (dirty or untracked) else ""
    except Exception:
        commit = "unknown"
    return {"git_commit": commit, "python": platform.python_version(), "sklearn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__}


def load_features(df, groups):
    cols = [c for g in groups for c in GROUPS[g]]
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    for c in cols:
        if c in LOG_AF_COLUMNS:
            X[c] = np.log10(X[c] + AF_EPS)
        elif c in LOG1P_COLUMNS:
            X[c] = np.log1p(X[c])
    return X.to_numpy(dtype=float)


def scores(model, X):
    return model.decision_function(X)


def main():
    df = pd.read_csv(SRC, low_memory=False)
    y = df["y"].astype(int).to_numpy()
    genes = df["base__hugo"].to_numpy()
    info = run_info()
    rows = []
    plan = [(fs, "gene_disjoint") for fs in FEATURE_SETS] + [("conservation+allele_frequency", "random"), ("all_three", "random")]
    for fs, split in plan:
        X = load_features(df, FEATURE_SETS[fs])
        for rep in REPEATS:
            if split == "gene_disjoint":
                folds = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes)
            else:
                folds = StratifiedKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y)
            for k, (tr, te) in enumerate(folds):
                shared = len(set(genes[tr]) & set(genes[te]))
                for name, make in MODELS.items():
                    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), make())
                    model.fit(X[tr], y[tr])
                    pred = model.predict(X[te])
                    s = scores(model, X[te])
                    rows.append({"method": name, "feature_set": fs, "split": split, "repeat": rep, "fold": k,
                                 "n_train": len(tr), "n_test": len(te), "genes_shared_train_test": shared,
                                 "balanced_accuracy": balanced_accuracy_score(y[te], pred),
                                 "macro_f1": f1_score(y[te], pred, average="macro"),
                                 "mcc": matthews_corrcoef(y[te], pred),
                                 "roc_auc": roc_auc_score(y[te], s), **info})
                print(f"{fs:32s} {split:14s} repeat {rep} fold {k} done", flush=True)
    folds_df = pd.DataFrame(rows)
    folds_df.to_csv(FOLDS, index=False)
    metrics = ["balanced_accuracy", "macro_f1", "mcc", "roc_auc"]
    summary = folds_df.groupby(["feature_set", "split", "method"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary["n_folds"] = folds_df.groupby(["feature_set", "split", "method"]).size().to_numpy()
    for k, v in info.items():
        summary[k] = v
    summary.round(4).to_csv(SUMMARY, index=False)
    print(summary[["feature_set", "split", "method", "balanced_accuracy_mean", "balanced_accuracy_std", "roc_auc_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
