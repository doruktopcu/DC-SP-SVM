"""Exploratory SP-SVM variants on the balanced 10k subsample (mid-report, quick tests).

Control = the three-stage run from spsvm_prelim3 (pilot second coordinate, RBF stages, RBF final).
Steps: 1 final classifier (logreg, RBF with inner-CV C); 2 cross-fitting off; 3 linear stages;
4 all other orders of the three groups. Same 15 gene-disjoint folds as every other run.
Writes results/spsvm_variants_folds.csv and results/spsvm_variants_summary.csv.
Exploratory: variants are compared to the control on the same test folds, so no variant
is reported as final. Settings that win here need nested CV before they are reported.
"""
import itertools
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
from spsvm.feature_groups import GROUPS  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402

SRC = ROOT / "data" / "clinvar_base_data_s" / "subsample_10k_seed0.csv.gz"
FOLDS = ROOT / "results" / "spsvm_variants_folds.csv"
SUMMARY = ROOT / "results" / "spsvm_variants_summary.csv"
REPEATS = [0, 1, 2]
N_SPLITS = 5
CAP = ["conservation", "allele_frequency", "protein_predictors"]
ABBR = {"conservation": "C", "allele_frequency": "A", "protein_predictors": "P"}

VARIANTS = [("control", {}, CAP)]
VARIANTS += [("step1_final_logreg", {"final": "logreg"}, CAP),
             ("step1_final_rbf_tuned", {"final": "rbf_tuned"}, CAP)]
VARIANTS += [("step2_cross_fit_off", {"cv": None}, CAP)]
VARIANTS += [("step3_stage_linear", {"stage_kernel": "linear"}, CAP)]
VARIANTS += [("step4_order_" + "".join(ABBR[g] for g in o), {}, list(o))
             for o in itertools.permutations(CAP) if list(o) != CAP]


def stage_indices(order):
    b = np.cumsum([0] + [len(GROUPS[g]) for g in order])
    return [list(range(b[i], b[i + 1])) for i in range(len(order))]


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    df = pd.read_csv(SRC, low_memory=False)
    y = df["y"].astype(int).to_numpy()
    genes = df["base__hugo"].to_numpy()
    info = run_info()
    rows = []
    for name, kw, order in VARIANTS:
        X = load_features(df, order)
        idx = stage_indices(order)
        cv = kw.get("cv", 5)
        extra = {k: v for k, v in kw.items() if k != "cv"}
        for rep in REPEATS:
            folds = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes)
            for k, (tr, te) in enumerate(folds):
                model = SequentialProjectionSVM(idx, cv=cv, random_state=rep, **extra).fit(X[tr], y[tr], groups=genes[tr])
                pred = model.predict(X[te])
                z = model.transform(X[te])
                rows.append({"variant": name, "order": "-".join(ABBR[g] for g in order), "repeat": rep, "fold": k,
                             "balanced_accuracy": balanced_accuracy_score(y[te], pred),
                             "macro_f1": f1_score(y[te], pred, average="macro"),
                             "mcc": matthews_corrcoef(y[te], pred),
                             "roc_auc": roc_auc_score(y[te], model.decision_function(X[te])),
                             "coord_correlation": float(np.corrcoef(z[:, 0], z[:, 1])[0, 1]), **info})
            print(f"{name:26s} repeat {rep} done", flush=True)
    folds = pd.DataFrame(rows)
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
        for n, pv, dv, pa in zip(names, holm(p), d, p):
            summ.loc[summ.variant == n, f"diff_{metric}_vs_control"] = dv
            summ.loc[summ.variant == n, f"p_holm_{metric}_vs_control"] = pv
    summ.round(6).to_csv(SUMMARY, index=False)
    show = ["variant", "order", "balanced_accuracy_mean", "roc_auc_mean", "coord_correlation_mean",
            "diff_roc_auc_vs_control", "p_holm_roc_auc_vs_control", "diff_balanced_accuracy_vs_control", "p_holm_balanced_accuracy_vs_control"]
    print(summ[[c for c in show if c in summ.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
