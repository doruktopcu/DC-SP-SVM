"""The standard benchmark on the clean dataset (Step 13). python scripts/run_standard.py <mode> <repeat> [subsample]
Data: data/clinvar_base_data_s/clean_<subsample>.csv.gz (default clean_10k_seed0): 5,000 per class from the 199,011 clean variants.
Features: 29 annotation features (C 0-8 conservation, A 9-20 allele frequency, P 21-28 protein predictors) + 19 substitution
features (S 29-47: BLOSUM62, Grantham, hydropathy, volume, charge, polarity, flags, transition). Gene-disjoint folds, 5 folds, one repeat per call.
modes: base  - baselines on 29 and 48 features; SP-SVM (logistic final) with fixed partitions; nested choice of the partition
       gamma - stage gamma = m x 'scale', m in {0.25, 0.5, 1, 2, 4}: outer sweep and nested (inner 3-fold) choice of m, for C | A+P+S
       interp - per-stage diagnostics on out-of-fold stage scores of the first fold (saves results/std_interp_*.csv)
Python 3.12.1 / scikit-learn 1.6.0."""
import sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, LinearSVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from spsvm.substitution import COLUMNS as SUBCOLS  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402
from run_remaining import metric_row, prep, score_of  # noqa: E402
from run_spsvm_variants import CAP, N_SPLITS  # noqa: E402

D, RES, INFO = ROOT / "data" / "clinvar_base_data_s", ROOT / "results", run_info()
C_, A_, P_, S_ = list(range(0, 9)), list(range(9, 21)), list(range(21, 29)), list(range(29, 48))
PARTS = {"3_stages_C_A_P": [C_, A_, P_], "2_stages_C_AP": [C_, A_ + P_], "3_stages_C_AP_S": [C_, A_ + P_, S_],
         "2_stages_C_APS": [C_, A_ + P_ + S_], "4_stages_C_A_P_S": [C_, A_, P_, S_], "3_stages_C_A_PS": [C_, A_, P_ + S_]}
GRID = [0.25, 0.5, 1.0, 2.0, 4.0]


def load(sub):
    df = pd.read_csv(D / f"clean_{sub}.csv.gz", low_memory=False)
    X = np.hstack([load_features(df, CAP), df[SUBCOLS].to_numpy(float)])
    return df, X, df["label"].to_numpy(int), df["base__hugo"].to_numpy()


def outer(y, X, genes, rep):
    return enumerate(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes))


def inner_score(X, y, genes, rep, make):
    sc = []
    for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=rep).split(X, y, genes):
        m = make().fit(X[a], y[a], groups=genes[a])
        sc.append(balanced_accuracy_score(y[b], m.predict(X[b])))
    return float(np.mean(sc))


def row(name, rep, k, y, m, Xte, **kw):
    return {"variant": name, "repeat": rep, "fold": k, **metric_row(y, m.predict(Xte), m.decision_function(Xte)), **kw, **INFO}


def mode_base(rep, sub):
    df, X, y, genes = load(sub)
    X29 = X[:, :29]
    rows = []
    base = {"logistic_regression": lambda: make_pipeline(*prep(), LogisticRegression(max_iter=2000)),
            "linear_svm": lambda: make_pipeline(*prep(), LinearSVC(C=1.0, dual=False, max_iter=5000)),
            "rbf_svm": lambda: make_pipeline(*prep(), SVC(kernel="rbf", C=1.0, gamma="scale"))}
    for k, (tr, te) in outer(y, X, genes, rep):
        for name, make in base.items():
            for tag, XX in (("29", X29), ("48", X)):
                t = time.perf_counter(); m = make().fit(XX[tr], y[tr])
                rows.append({"variant": f"{name}_{tag}", "repeat": rep, "fold": k, **metric_row(y[te], m.predict(XX[te]), score_of(m, XX[te])), "fit_s": time.perf_counter() - t, **INFO})
        for name, g in PARTS.items():
            t = time.perf_counter()
            m = SequentialProjectionSVM(g, final="logreg", random_state=rep).fit(X[tr], y[tr], groups=genes[tr])
            rows.append(row(name, rep, k, y[te], m, X[te], fit_s=time.perf_counter() - t))
        scores = {n: inner_score(X[tr], y[tr], genes[tr], rep, lambda g=g: SequentialProjectionSVM(g, final="logreg", random_state=rep)) for n, g in PARTS.items()}
        best = max(scores, key=scores.get)
        m = SequentialProjectionSVM(PARTS[best], final="logreg", random_state=rep).fit(X[tr], y[tr], groups=genes[tr])
        rows.append(row("nested_partition_choice", rep, k, y[te], m, X[te], chosen=best))
        print(f"{sub} base rep {rep} fold {k} chose {best}", flush=True)
        pd.DataFrame(rows).to_csv(RES / f"std_{sub}_base_r{rep}.csv", index=False)


def mode_gamma(rep, sub):
    df, X, y, genes = load(sub)
    g = PARTS["2_stages_C_APS"]
    rows = []
    for k, (tr, te) in outer(y, X, genes, rep):
        inner = {}
        for gm in GRID:
            mk = lambda gm=gm: SequentialProjectionSVM(g, final="logreg", gamma_mult=gm, random_state=rep)
            inner[gm] = inner_score(X[tr], y[tr], genes[tr], rep, mk)
            m = mk().fit(X[tr], y[tr], groups=genes[tr])
            rows.append(row(f"gamma_x{gm}", rep, k, y[te], m, X[te], inner_ba=inner[gm]))
        best = max(inner, key=inner.get)
        r = [x for x in rows if x["variant"] == f"gamma_x{best}" and x["fold"] == k][0]
        rows.append({**r, "variant": "gamma_nested_choice", "chosen": best})
        print(f"{sub} gamma rep {rep} fold {k} chose x{best}", flush=True)
        pd.DataFrame(rows).to_csv(RES / f"std_{sub}_gamma_r{rep}.csv", index=False)


if __name__ == "__main__":
    mode, rep = sys.argv[1], int(sys.argv[2])
    sub = sys.argv[3] if len(sys.argv) > 3 else "10k_seed0"
    {"base": mode_base, "gamma": mode_gamma}[mode](rep, sub)
