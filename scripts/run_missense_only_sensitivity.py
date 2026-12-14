"""Sensitivity analysis: restrict the data to variants that are missense on OpenCRAVAT's primary transcript.

ClinVar's "missense" filter matches a variant if ANY transcript annotation is missense, but 5% of the
annotated variants are synonymous, intronic, start-lost, stop-gained, splice-site or UTR variants on the primary
(MANE) transcript, and these are strongly class-skewed (see results/data_summary_consequence.csv).
Step 1: draw a new balanced subsample (5,000 per class, seed 0) from labelled variants with a gene symbol and
        base__so == MIS; writes data/clinvar_base_data_s/subsample_10k_mis_only_seed0.csv.gz (the original
        subsample is not changed) and results/subsample_mis_only_counts.csv.
Step 2: run the main methods on it with the same protocol (gene-disjoint 5 x 3 folds, default settings).
Writes results/missense_only_folds.csv and results/missense_only_summary.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.baselines import FULL_DIM  # noqa: E402
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402
from run_spsvm_variants import CAP, N_SPLITS, REPEATS, stage_indices  # noqa: E402

D = ROOT / "data" / "clinvar_base_data_s"
OUT_SUB = D / "subsample_10k_mis_only_seed0.csv.gz"
SEED, N_PER_CLASS = 0, 5000


def draw():
    ext = pd.read_csv(D / "extract_groups.csv.gz", low_memory=False)
    ann = pd.read_csv(D / "annotated_with_clinvar_labels.csv", usecols=["base__original_line", "base__so"], low_memory=False)
    ann = ann.drop_duplicates("base__original_line")
    ext = ext.merge(ann, on="base__original_line", how="left")
    counts = [("labelled", int(ext["y"].isin([0, 1]).sum()))]
    lab = ext[ext["y"].isin([0, 1]) & ext["base__hugo"].notna()]
    counts.append(("labelled with gene", len(lab)))
    lab = lab[lab["base__so"] == "MIS"]
    counts += [("labelled with gene, missense on primary transcript", len(lab)),
               ("available positive", int((lab["y"] == 1).sum())), ("available negative", int((lab["y"] == 0).sum()))]
    sub = pd.concat([lab[lab["y"] == c].sample(n=N_PER_CLASS, random_state=SEED) for c in (1, 0)]).sample(frac=1, random_state=SEED)
    counts += [("subsample rows", len(sub)), ("subsample genes", int(sub["base__hugo"].nunique()))]
    sub.to_csv(OUT_SUB, index=False, compression="gzip")
    pd.DataFrame(counts, columns=["step", "count"]).to_csv(ROOT / "results" / "subsample_mis_only_counts.csv", index=False)
    for k, v in counts:
        print(f"{k:60s} {v}")
    return sub


def main():
    sub = draw()
    y = sub["y"].astype(int).to_numpy()
    genes = sub["base__hugo"].to_numpy()
    X = load_features(sub, CAP)
    idx = stage_indices(CAP)
    info = run_info()
    models = {
        "linear_svm": lambda: FULL_DIM["linear_svm"][0](),
        "logistic_regression": lambda: FULL_DIM["logistic_regression"][0](),
        "rbf_svm": lambda: FULL_DIM["rbf_svm"][0](),
        "sp_svm_rbf_final": lambda r: SequentialProjectionSVM(idx, random_state=r),
        "sp_svm_logistic_final": lambda r: SequentialProjectionSVM(idx, final="logreg", random_state=r),
    }
    rows = []
    for name, make in models.items():
        for rep in REPEATS:
            for k, (tr, te) in enumerate(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes)):
                if name.startswith("sp_svm"):
                    m = make(rep).fit(X[tr], y[tr], groups=genes[tr])
                else:
                    m = make().fit(X[tr], y[tr])
                pred = m.predict(X[te])
                rows.append({"method": name, "repeat": rep, "fold": k, "balanced_accuracy": balanced_accuracy_score(y[te], pred),
                             "macro_f1": f1_score(y[te], pred, average="macro"), "mcc": matthews_corrcoef(y[te], pred),
                             "roc_auc": roc_auc_score(y[te], m.decision_function(X[te])), **info})
        print(name, "done", flush=True)
    f = pd.DataFrame(rows)
    f.to_csv(ROOT / "results" / "missense_only_folds.csv", index=False)
    s = f.groupby("method")[["balanced_accuracy", "macro_f1", "mcc", "roc_auc"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.reset_index().round(6).to_csv(ROOT / "results" / "missense_only_summary.csv", index=False)
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
