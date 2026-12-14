"""Does the two-stage result hold up? python scripts/run_robustness.py draw <seed> | scale

draw <seed>: a fresh balanced 10k subsample (5,000 per class) drawn from labelled variants with a gene symbol,
  EXCLUDING every variant of the main 10k subsample (subsample_10k_seed0), so it is new data from the same source.
  Gene-disjoint 5 x 3 folds. Runs: logistic regression, linear SVM, RBF-SVM; SP-SVM (logistic final) with five stage
  partitions of the 29 features (C: conservation, A: allele frequency, P: protein predictors); and the nested choice of
  the partition (inner 3-fold gene-grouped CV, balanced accuracy) -- the partition is chosen anew on each draw.
  Writes data/clinvar_base_data_s/subsample_10k_seed<seed>_new.csv.gz and results/robust_seed<seed>_{folds,summary}.csv.
scale: the PRE-SPECIFIED two-stage (C | A+P) and one-stage SP-SVM on the 30k subsample, paired with the stored rows
  of results/scale30k_folds.csv (same folds). Writes results/robust_scale30k_{folds,summary}.csv.
Python 3.12.1 / scikit-learn 1.6.0, default hyperparameters.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, LinearSVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402
from run_remaining import metric_row, prep, score_of  # noqa: E402
from run_spsvm_variants import CAP, N_SPLITS, REPEATS, holm  # noqa: E402

D = ROOT / "data" / "clinvar_base_data_s"
RES = ROOT / "results"
INFO = run_info()
C_, A_, P_ = list(range(0, 9)), list(range(9, 21)), list(range(21, 29))
PARTS = {"1_stage_all_29": [C_ + A_ + P_], "2_stages_CA_P": [C_ + A_, P_], "2_stages_C_AP": [C_, A_ + P_], "3_stages_C_A_P": [C_, A_, P_],
         "6_stages_halves": [C_[:4], C_[4:], A_[:6], A_[6:], P_[:4], P_[4:]]}


def fresh_draw(seed):
    ext = pd.read_csv(D / "extract_groups.csv.gz", low_memory=False)
    main = pd.read_csv(D / "subsample_10k_seed0.csv.gz", usecols=["base__original_line"], low_memory=False)
    lab = ext[ext["y"].isin([0, 1]) & ext["base__hugo"].notna() & ~ext["base__original_line"].isin(main["base__original_line"])]
    sub = pd.concat([lab[lab["y"] == c].sample(n=5000, random_state=seed) for c in (1, 0)]).sample(frac=1, random_state=seed).reset_index(drop=True)
    sub.to_csv(D / f"subsample_10k_seed{seed}_new.csv.gz", index=False, compression="gzip")
    print(f"fresh draw seed {seed}: {len(sub)} variants, {sub['base__hugo'].nunique()} genes; excluded the {len(main)} variants of the main subsample", flush=True)
    return sub


def paired(f, a, b, metric):
    x = f[f.variant == a].set_index(["repeat", "fold"]).sort_index()[metric]
    y = f[f.variant == b].set_index(["repeat", "fold"]).sort_index()[metric]
    return float((x - y).mean()), float(wilcoxon(x, y).pvalue)


def mode_draw(seed):
    sub = fresh_draw(seed)
    y = sub["y"].astype(int).to_numpy()
    genes = sub["base__hugo"].to_numpy()
    X = load_features(sub, CAP)
    base = {"logistic_regression": lambda: make_pipeline(*prep(), LogisticRegression(max_iter=2000)),
            "linear_svm": lambda: make_pipeline(*prep(), LinearSVC(C=1.0, dual=False, max_iter=5000)),
            "rbf_svm": lambda: make_pipeline(*prep(), SVC(kernel="rbf", C=1.0, gamma="scale"))}
    rows = []
    for rep in REPEATS:
        for k, (tr, te) in enumerate(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes)):
            for name, make in base.items():
                m = make().fit(X[tr], y[tr])
                rows.append({"variant": name, "repeat": rep, "fold": k, **metric_row(y[te], m.predict(X[te]), score_of(m, X[te])), **INFO})
            for name, g in PARTS.items():
                m = SequentialProjectionSVM(g, final="logreg", random_state=rep).fit(X[tr], y[tr], groups=genes[tr])
                rows.append({"variant": name, "repeat": rep, "fold": k, **metric_row(y[te], m.predict(X[te]), m.decision_function(X[te])), **INFO})
            inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=rep).split(X[tr], y[tr], genes[tr]))
            scores = {}
            for name, g in PARTS.items():
                sc = []
                for itr, ite in inner:
                    m = SequentialProjectionSVM(g, final="logreg", random_state=rep).fit(X[tr][itr], y[tr][itr], groups=genes[tr][itr])
                    sc.append(balanced_accuracy_score(y[tr][ite], m.predict(X[tr][ite])))
                scores[name] = float(np.mean(sc))
            best = max(scores, key=scores.get)
            m = SequentialProjectionSVM(PARTS[best], final="logreg", random_state=rep).fit(X[tr], y[tr], groups=genes[tr])
            rows.append({"variant": "nested_partition_choice", "chosen": best, "repeat": rep, "fold": k, **metric_row(y[te], m.predict(X[te]), m.decision_function(X[te])), **INFO})
            print(f"seed {seed} repeat {rep} fold {k} chose {best}", flush=True)
    f = pd.DataFrame(rows)
    f.to_csv(RES / f"robust_seed{seed}_folds.csv", index=False)
    s = f.groupby("variant")[["balanced_accuracy", "mcc", "roc_auc"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.reset_index()
    for a, b, tag in [("nested_partition_choice", "rbf_svm", "nested_vs_rbf"), ("nested_partition_choice", "3_stages_C_A_P", "nested_vs_3stages"),
                      ("nested_partition_choice", "logistic_regression", "nested_vs_logreg"), ("2_stages_C_AP", "3_stages_C_A_P", "2stage_vs_3stages"), ("2_stages_C_AP", "rbf_svm", "2stage_vs_rbf")]:
        for metric in ("balanced_accuracy", "roc_auc"):
            d, p = paired(f, a, b, metric)
            s.loc[s.variant == a, f"{tag}_d_{metric}"] = d
            s.loc[s.variant == a, f"{tag}_p_{metric}"] = p
    s.round(6).to_csv(RES / f"robust_seed{seed}_summary.csv", index=False)
    print(s[["variant", "balanced_accuracy_mean", "balanced_accuracy_std", "roc_auc_mean"]].round(4).to_string(index=False))
    print(f[f.variant == "nested_partition_choice"].chosen.value_counts().to_string())


def mode_scale():
    sub = pd.read_csv(D / "subsample_30k_seed0.csv.gz", low_memory=False)
    y = sub["y"].astype(int).to_numpy()
    genes = sub["base__hugo"].to_numpy()
    X = load_features(sub, CAP)
    rows = []
    for rep in REPEATS:
        for k, (tr, te) in enumerate(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes)):
            for name in ("2_stages_C_AP", "1_stage_all_29"):
                t = time.perf_counter()
                m = SequentialProjectionSVM(PARTS[name], final="logreg", random_state=rep).fit(X[tr], y[tr], groups=genes[tr])
                rows.append({"variant": name, "repeat": rep, "fold": k, "fit_s": time.perf_counter() - t, **metric_row(y[te], m.predict(X[te]), m.decision_function(X[te])), **INFO})
            print("scale30k", rep, k, "done", flush=True)
    f = pd.DataFrame(rows)
    ref = pd.read_csv(RES / "scale30k_folds.csv")
    f = pd.concat([f, ref.rename(columns={"method": "variant"})[["variant", "repeat", "fold", "fit_s", "balanced_accuracy", "macro_f1", "mcc", "roc_auc"]].assign(**INFO)], ignore_index=True)
    f.to_csv(RES / "robust_scale30k_folds.csv", index=False)
    s = f.groupby("variant")[["balanced_accuracy", "mcc", "roc_auc", "fit_s"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.reset_index()
    for a, b in [("2_stages_C_AP", "sp_svm_logistic_final"), ("2_stages_C_AP", "rbf_svm"), ("2_stages_C_AP", "logistic_regression"), ("1_stage_all_29", "sp_svm_logistic_final")]:
        for metric in ("balanced_accuracy", "roc_auc"):
            d, p = paired(f, a, b, metric)
            s.loc[s.variant == a, f"vs_{b}_d_{metric}"] = d
            s.loc[s.variant == a, f"vs_{b}_p_{metric}"] = p
    s.round(6).to_csv(RES / "robust_scale30k_summary.csv", index=False)
    print(s.round(4).T.to_string())


if __name__ == "__main__":
    if sys.argv[1] == "draw":
        mode_draw(int(sys.argv[2]))
    else:
        mode_scale()
