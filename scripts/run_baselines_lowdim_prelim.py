"""Low-dimensional baselines and Gaussian naive Bayes on all three audited groups (mid-report).

Same subsample and the same gene-disjoint folds as run_baselines_prelim.py and
run_spsvm_prelim.py (StratifiedGroupKFold, 5 folds, repeats 0-2), so every method is paired.
Default hyperparameters, no nested CV.
Writes results/baselines_lowdim_prelim_folds.csv and results/baselines_lowdim_prelim_summary.csv.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.baselines import FULL_DIM, LOW_DIM, scores  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402

SRC = ROOT / "data" / "clinvar_base_data_s" / "subsample_10k_seed0.csv.gz"
FOLDS = ROOT / "results" / "baselines_lowdim_prelim_folds.csv"
SUMMARY = ROOT / "results" / "baselines_lowdim_prelim_summary.csv"
GROUPS_USED = ["conservation", "allele_frequency", "protein_predictors"]
REPEATS = [0, 1, 2]
N_SPLITS = 5
MODELS = {**LOW_DIM, "gaussian_nb": FULL_DIM["gaussian_nb"]}


def main():
    df = pd.read_csv(SRC, low_memory=False)
    y = df["y"].astype(int).to_numpy()
    genes = df["base__hugo"].to_numpy()
    X = load_features(df, GROUPS_USED)
    info = run_info()
    rows = []
    for rep in REPEATS:
        for k, (tr, te) in enumerate(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes)):
            for name, (make, dim) in MODELS.items():
                model = make().fit(X[tr], y[tr])
                pred = model.predict(X[te])
                rows.append({"method": name, "dim": dim if dim else "all", "feature_set": "all_three",
                             "split": "gene_disjoint", "repeat": rep, "fold": k,
                             "n_train": len(tr), "n_test": len(te),
                             "balanced_accuracy": balanced_accuracy_score(y[te], pred),
                             "macro_f1": f1_score(y[te], pred, average="macro"),
                             "mcc": matthews_corrcoef(y[te], pred),
                             "roc_auc": roc_auc_score(y[te], scores(model, X[te])), **info})
            print(f"repeat {rep} fold {k} done", flush=True)
    folds = pd.DataFrame(rows)
    folds.to_csv(FOLDS, index=False)
    metrics = ["balanced_accuracy", "macro_f1", "mcc", "roc_auc"]
    summary = folds.groupby(["method", "dim"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    for key, v in info.items():
        summary[key] = v
    summary.round(4).to_csv(SUMMARY, index=False)
    print(summary[["method", "dim", "balanced_accuracy_mean", "balanced_accuracy_std", "roc_auc_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
