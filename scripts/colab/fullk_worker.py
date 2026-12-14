"""Worker of the Colab bundles: RBF-SVM and SP-SVM on all 199,011 clean variants (Steps 16 and 17).

  python fullk_worker.py run <method> <repeat> <fold> [cache_mb]   one outer fold -> results/fullk_<method>_r<repeat>_f<fold>.csv
  python fullk_worker.py check <method> [cache_mb]                  the 10,000-variant check -> results/check_<method>.csv
  python fullk_worker.py scores <method> <repeat> <fold> [cache_mb]
        Step 17 (thresholds): the same fit as run, and also the scores, saved to results/scores_<method>_r<repeat>_f<fold>.npz:
          te_idx, te_y, te_score   every test variant (row index in full_kernel_data.npz, label, decision value)
          tr_idx, tr_y, tr_oof     every training variant with an out-of-fold score, from which a threshold can be chosen
                                   without the test fold. SP-SVM: the final classifier's decision value on the cross-fitted
                                   map z_T it was trained on (keep_stage_z, no extra fit). RBF-SVM: decision values from
                                   5-fold gene-grouped cross-validation inside the training fold (the folds SP-SVM uses for
                                   its cross-fitting), the same scores that CalibratedClassifierCV(ensemble=False) calibrates.
        and the metric row to results/thr_<method>_r<repeat>_f<fold>.csv, written last, with the difference to the Step 16 run
        of the same fold (expected_step16.json): with the same seeds the fit must be the same.
  python fullk_worker.py smoke <method> [cache_mb]                  the scores path on the 10,000-variant part of the check
        -> results/smoke_<method>.csv, compared with the Mac (expected_smoke.json)

The same computation as scripts/run_full_kernel.py of the project, on the bundled feature matrix (the 29 audited features of
clean_v2 after the project's transforms), the bundled outer fold assignments (gene-disjoint StratifiedGroupKFold(5, shuffle,
random_state=repeat), computed on the Mac) and integer gene codes in the same sorted order as the gene symbols, so the
gene-grouped cross-fitting inside SP-SVM builds the same folds with scikit-learn 1.6.0.
"""
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scipy  # noqa: E402
import sklearn  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from spsvm.estimator import SequentialProjectionSVM  # noqa: E402

warnings.filterwarnings("ignore")
RES = HERE / "results"
C_, A_, P_ = list(range(0, 9)), list(range(9, 21)), list(range(21, 29))
MAIN_G = [C_, A_ + P_]
METHODS = ("sp_main_balanced", "rbf_svm_balanced", "sp_main", "rbf_svm")


def load():
    d = np.load(HERE / "full_kernel_data.npz", allow_pickle=False)
    return d["X"], d["y"], d["gene_code"], {r: d[f"fold_r{r}"] for r in range(3)}


def split(assign, k):
    return np.flatnonzero(assign != k), np.flatnonzero(assign == k)


def make(method, rep, cache_mb):
    cw = "balanced" if method.endswith("_balanced") else None
    if method.startswith("rbf_svm"):
        return "base", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                     SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=cw, cache_size=cache_mb))
    if method.startswith("sp_main"):
        return "sp", SequentialProjectionSVM(MAIN_G, final="logreg", random_state=rep, class_weight=cw, cache_size=cache_mb)
    raise ValueError(method)


def info():
    man = json.loads((HERE / "manifest.json").read_text())
    try:
        import pandas
        pv = pandas.__version__
    except ImportError:
        pv = ""
    return {"git_commit": man["source_commit"], "python": platform.python_version(), "sklearn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pv, "scipy": scipy.__version__, "platform": "colab" if "COLAB_RELEASE_TAG" in os.environ else platform.system(),
            "machine": platform.machine(), "cpu_count": os.cpu_count()}


def fit_eval(method, rep, X, y, genes, tr, te, cache_mb, model=False):
    kind, m = make(method, rep, cache_mb)
    if model and kind == "sp":
        m.set_params(keep_stage_z=True)  # stores the cross-fitted training maps; the fit itself is unchanged
    t = time.perf_counter()
    if kind == "sp":
        m.fit(X[tr], y[tr], groups=genes[tr])
    else:
        m.fit(X[tr], y[tr])
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    pred, score = m.predict(X[te]), m.decision_function(X[te])
    predict_s = time.perf_counter() - t
    if kind == "base":
        sv, sv_stages = int(m[-1].n_support_.sum()), ""
    else:
        s = [int(st[3].n_support_.sum()) for st in m.stages_]
        sv, sv_stages = sum(s), "|".join(map(str, s))
    row = {"variant": method, "repeat": rep, "n_train": len(tr), "n_test": len(te), "pos_rate_train": float(y[tr].mean()),
           "balanced_accuracy": balanced_accuracy_score(y[te], pred), "macro_f1": f1_score(y[te], pred, average="macro"),
           "mcc": matthews_corrcoef(y[te], pred), "roc_auc": roc_auc_score(y[te], score), "fit_s": fit_s, "predict_s": predict_s,
           "n_sv": sv, "n_sv_stages": sv_stages, "cache_mb": cache_mb}
    if kind == "sp":
        z = m.transform(X[te])
        row["coord_correlation"] = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
    if model:
        return {**row, **info()}, kind, m, score
    return {**row, **info()}


def oof_scores(method, kind, m, rep, X, y, genes, tr, cache_mb):
    """Out-of-fold scores of the training variants (see the module docstring); returns (scores, seconds of extra fitting)."""
    if kind == "sp":
        return m.final_.decision_function(m.stage_z_train_[-1]), 0.0
    t = time.perf_counter()
    inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X[tr], y[tr], genes[tr]))
    s = cross_val_predict(make(method, rep, cache_mb)[1], X[tr], y[tr], cv=inner, method="decision_function")
    return s, time.perf_counter() - t


def fit_scores(method, rep, X, y, genes, tr, te, cache_mb):
    row, kind, m, te_score = fit_eval(method, rep, X, y, genes, tr, te, cache_mb, model=True)
    tr_oof, oof_s = oof_scores(method, kind, m, rep, X, y, genes, tr, cache_mb)
    row["oof_fit_s"] = oof_s
    row["oof_roc_auc"] = roc_auc_score(y[tr], tr_oof)
    arrays = {"te_idx": te.astype(np.int32),"te_y": y[te].astype(np.int8), "te_score": np.asarray(te_score, float),
              "tr_idx": tr.astype(np.int32), "tr_y": y[tr].astype(np.int8), "tr_oof": np.asarray(tr_oof, float)}
    return row, arrays


def save_npz(arrays, path):
    RES.mkdir(exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def compare(row, exp, prefix):
    """Differences to an expected run of the same fit (support vectors, balanced accuracy, ROC-AUC)."""
    row[f"same_n_sv_as_{prefix}"] = row["n_sv"] == exp["n_sv"]
    row[f"ba_diff_to_{prefix}"] = row["balanced_accuracy"] - exp["balanced_accuracy"]
    row[f"auc_diff_to_{prefix}"] = row["roc_auc"] - exp["roc_auc"]
    return row[f"same_n_sv_as_{prefix}"] and abs(row[f"ba_diff_to_{prefix}"]) < 1e-9 and abs(row[f"auc_diff_to_{prefix}"]) < 1e-9


def write(row, path):
    import csv
    RES.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    tmp.replace(path)  # the result file appears only when complete


def run(method, rep, fold, cache_mb):
    X, y, genes, folds = load()
    tr, te = split(folds[rep], fold)
    row = {**fit_eval(method, rep, X, y, genes, tr, te, cache_mb), "fold": fold}
    write(row, RES / f"fullk_{method}_r{rep}_f{fold}.csv")
    print(method, "repeat", rep, "fold", fold, f"BA {row['balanced_accuracy']:.4f} AUC {row['roc_auc']:.4f} fit {row['fit_s']:.0f}s "
          f"predict {row['predict_s']:.0f}s SV {row['n_sv']}", flush=True)


def check(method, cache_mb):
    """Fit on the 10,000-variant part of the training fold (repeat 0, fold 0) used for the timing on the Mac; compare."""
    X, y, genes, folds = load()
    tr, te = split(folds[0], 0)
    part = train_test_split(tr, train_size=10_000, stratify=y[tr], random_state=0)[0]
    te10 = train_test_split(te, train_size=10_000, stratify=y[te], random_state=0)[0]
    row = {**fit_eval(method, 0, X, y, genes, part, te10, cache_mb), "fold": 0, "n_part": len(part)}
    exp = json.loads((HERE / "expected_check.json").read_text())[method]
    row["same_n_sv_as_mac"] = row["n_sv"] == exp["n_sv"]
    row["ba_diff_to_mac"] = row["balanced_accuracy"] - exp["balanced_accuracy"]
    row["auc_diff_to_mac"] = row["roc_auc"] - exp["roc_auc"]
    write(row, RES / f"check_{method}.csv")
    same = row["same_n_sv_as_mac"] and abs(row["ba_diff_to_mac"]) < 1e-9 and abs(row["auc_diff_to_mac"]) < 1e-9
    print(f"check {method}: fit {row['fit_s']:.1f}s, SV {row['n_sv']} (Mac {exp['n_sv']}), BA {row['balanced_accuracy']:.6f} "
          f"(Mac {exp['balanced_accuracy']:.6f}), AUC {row['roc_auc']:.6f} (Mac {exp['roc_auc']:.6f}) -> "
          f"{'IDENTICAL to the Mac' if same else 'DIFFERENT from the Mac'}", flush=True)


def scores(method, rep, fold, cache_mb):
    X, y, genes, folds = load()
    tr, te = split(folds[rep], fold)
    row, arrays = fit_scores(method, rep, X, y, genes, tr, te, cache_mb)
    row["fold"] = fold
    exp = json.loads((HERE / "expected_step16.json").read_text())[f"{method}_r{rep}_f{fold}"]
    same = compare(row, exp, "step16")
    save_npz(arrays, RES / f"scores_{method}_r{rep}_f{fold}.npz")
    write(row, RES / f"thr_{method}_r{rep}_f{fold}.csv")  # last: marks the job as complete
    print(method, "repeat", rep, "fold", fold, f"BA {row['balanced_accuracy']:.4f} AUC {row['roc_auc']:.4f} fit {row['fit_s']:.0f}s "
          f"oof {row['oof_fit_s']:.0f}s SV {row['n_sv']} -> {'same as Step 16' if same else 'DIFFERENT from Step 16'}", flush=True)


def smoke(method, cache_mb):
    """The scores path on the 10,000-variant part of the check (repeat 0, fold 0), compared with the Mac."""
    X, y, genes, folds = load()
    tr, te = split(folds[0], 0)
    part = train_test_split(tr, train_size=10_000, stratify=y[tr], random_state=0)[0]
    te10 = train_test_split(te, train_size=10_000, stratify=y[te], random_state=0)[0]
    row, arrays = fit_scores(method, 0, X, y, genes, part, te10, cache_mb)
    row.update(fold=0, n_part=len(part), oof_mean=float(arrays["tr_oof"].mean()))
    path = HERE / "expected_smoke.json"
    if path.exists():  # absent only while the bundle is being built (the Mac run that makes it)
        exp = json.loads(path.read_text())[method]
        same = compare(row, exp, "mac") and abs(row["oof_mean"] - exp["oof_mean"]) < 1e-9
        row["oof_mean_diff_to_mac"] = row["oof_mean"] - exp["oof_mean"]
        verdict = "IDENTICAL to the Mac" if same else "DIFFERENT from the Mac"
    else:
        verdict = "no Mac reference"
    write(row, RES / f"smoke_{method}.csv")
    print(f"smoke {method}: fit {row['fit_s']:.1f}s, oof {row['oof_fit_s']:.1f}s, SV {row['n_sv']}, BA {row['balanced_accuracy']:.6f}, "
          f"AUC {row['roc_auc']:.6f}, OOF AUC {row['oof_roc_auc']:.6f} -> {verdict}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 2000)
    elif cmd == "check":
        check(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2000)
    elif cmd == "scores":
        scores(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 2000)
    elif cmd == "smoke":
        smoke(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2000)
    else:
        raise SystemExit(__doc__)
