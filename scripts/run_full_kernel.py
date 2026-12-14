"""RBF-SVM and SP-SVM on all 199,011 clean variants (Step 16).

  python scripts/run_full_kernel.py run <method> <repeat> <fold>    one outer fold of one method
  python scripts/run_full_kernel.py timing <method> <n>             cost on a part of the data (to plan the run)

Same data and folds as `run_final.py full` (the linear models on all variants): clean_v2 (199,011 clean variants, natural class
ratio, 30% pathogenic), the 29 audited features, gene-disjoint StratifiedGroupKFold(5, shuffle, random_state=repeat), repeats
0-2. One (method, repeat, fold) per call, so the 15 x methods jobs can run in parallel (xargs -P).

methods (all with median imputation and missing indicators, standardisation, C = 1, gamma = "scale", as on the subsamples):
  rbf_svm_balanced   RBF-SVM on all 29 features, class_weight="balanced"
  sp_main_balanced   main SP-SVM (C | A+P, RBF stages, 5-fold gene-grouped cross-fitting, linear-SVM second coordinate, d = 2,
                     logistic final), class_weight="balanced" in every stage, direction and the final classifier
  rbf_svm, sp_main   the same without class weights (default threshold), to compare with the unweighted linear models
On a balanced subsample class_weight="balanced" changes nothing, so the balanced versions are the subsample methods carried
over to the natural class ratio; they are compared with the balanced linear models of results/final_v2_full_r*.csv.
The libsvm kernel cache is raised to CACHE_MB (speed only; the fitted models are the same).

run    -> results/fullk_<method>_r<repeat>_f<fold>.csv (one row: metrics, fit and predict time, support vectors, versions)
timing -> results/fullk_timing_<method>_n<n>.csv (fit on a stratified random n-variant part of the training fold of repeat 0,
          fold 0; predict 10,000 variants of its test fold)
Python 3.12.1 / scikit-learn 1.6.0.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.baselines import _prep  # noqa: E402
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from run_final import INFO, MAIN_G, folds, load  # noqa: E402
from run_remaining import metric_row, score_of  # noqa: E402

RES = ROOT / "results"
SUB = "v2"
CACHE_MB = 800


def make(method, rep):
    cw = "balanced" if method.endswith("_balanced") else None
    if method.startswith("rbf_svm"):
        return "base", make_pipeline(*_prep(), SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=cw, cache_size=CACHE_MB))
    if method.startswith("sp_main"):
        return "sp", SequentialProjectionSVM(MAIN_G, final="logreg", random_state=rep, class_weight=cw, cache_size=CACHE_MB)
    raise ValueError(method)


def n_support(kind, m):
    if kind == "base":
        return int(m[-1].n_support_.sum()), ""
    sv = [int(s[3].n_support_.sum()) for s in m.stages_]
    return sum(sv), "|".join(map(str, sv))


def fit_eval(method, rep, X, y, genes, tr, te):
    kind, m = make(method, rep)
    t = time.perf_counter()
    if kind == "sp":
        m.fit(X[tr], y[tr], groups=genes[tr])
    else:
        m.fit(X[tr], y[tr])
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    pred, score = m.predict(X[te]), score_of(m, X[te])
    predict_s = time.perf_counter() - t
    sv, sv_stages = n_support(kind, m)
    row = {"variant": method, "repeat": rep, "n_train": len(tr), "n_test": len(te), "pos_rate_train": float(y[tr].mean()),
           **metric_row(y[te], pred, score), "fit_s": fit_s, "predict_s": predict_s, "n_sv": sv, "n_sv_stages": sv_stages,
           "cache_mb": CACHE_MB}
    if kind == "sp":
        z = m.transform(X[te])
        row["coord_correlation"] = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
    return {**row, **INFO}


def run(method, rep, fold):
    df, X, y, genes = load(SUB)
    del df  # only the feature matrix is needed; frees memory for parallel jobs
    for k, (tr, te) in folds(X, y, genes, rep):
        if k == fold:
            row = {**fit_eval(method, rep, X, y, genes, tr, te), "fold": k}
            pd.DataFrame([row]).to_csv(RES / f"fullk_{method}_r{rep}_f{k}.csv", index=False)
            print(method, "repeat", rep, "fold", k, f"BA {row['balanced_accuracy']:.4f} AUC {row['roc_auc']:.4f} fit {row['fit_s']:.0f}s "
                  f"predict {row['predict_s']:.0f}s SV {row['n_sv']}", flush=True)
            return


def timing(method, n):
    df, X, y, genes = load(SUB)
    k, (tr, te) = next(iter(folds(X, y, genes, 0)))
    part = tr if n >= len(tr) else train_test_split(tr, train_size=n, stratify=y[tr], random_state=0)[0]
    te10 = train_test_split(te, train_size=10_000, stratify=y[te], random_state=0)[0]
    row = {**fit_eval(method, 0, X, y, genes, part, te10), "fold": k, "n_part": len(part)}
    pd.DataFrame([row]).to_csv(RES / f"fullk_timing_{method}_n{n}.csv", index=False)
    print("timing", method, n, f"fit {row['fit_s']:.1f}s predict(10k) {row['predict_s']:.1f}s SV {row['n_sv']} BA {row['balanced_accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == "timing":
        timing(sys.argv[2], int(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
