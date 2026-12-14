"""Scores of the unweighted linear models on all 199,011 clean variants, for the threshold study (Step 17).

  python scripts/run_thresholds_linear.py [repeat ...]     default: repeats 0 1 2

The laptop half of Step 17; the kernel half (SP-SVM, RBF-SVM) runs on Colab (scripts/make_colab_bundle.py thresholds). Same
data, folds and models as `run_final.py full` (logistic regression and linear SVM, no class weights, median imputation with
missing indicators, standardisation, C = 1). For every fold it saves, in the format of the Colab worker (fullk_worker.py scores):
  results/scores/scores_<method>_r<repeat>_f<fold>.npz   te_idx, te_y, te_score (test variants: row of clean_v2, label, decision
                       value of the model fitted on the training fold) and tr_idx, tr_y, tr_oof (training variants with
                       out-of-fold decision values from 5-fold gene-grouped cross-validation inside the training fold,
                       StratifiedGroupKFold(5, shuffle, random_state=repeat): the folds SP-SVM uses for its cross-fitting)
  results/thr_<method>_r<repeat>_f<fold>.csv            metrics at the default threshold and the difference to final_v2_full
results/scores/ is git-ignored (about 2 MB per fold); scripts/summarise_thresholds.py records the checksums of what it reads.
Python 3.12.1 / scikit-learn 1.6.0.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.baselines import _prep  # noqa: E402
from run_final import INFO, folds, load  # noqa: E402
from run_remaining import metric_row  # noqa: E402

RES = ROOT / "results"
SCORES = RES / "scores"
MODELS = {"logistic_regression": lambda: make_pipeline(*_prep(), LogisticRegression(max_iter=2000)),
          "linear_svm": lambda: make_pipeline(*_prep(), LinearSVC(C=1.0, dual=False, max_iter=5000))}


def main(reps):
    SCORES.mkdir(parents=True, exist_ok=True)
    df, X, y, genes = load("v2")
    del df
    ref = pd.concat([pd.read_csv(p) for p in sorted(RES.glob("final_v2_full_r[0-9].csv"))], ignore_index=True).set_index(["variant", "repeat", "fold"])
    for rep in reps:
        for k, (tr, te) in folds(X, y, genes, rep):
            inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X[tr], y[tr], genes[tr]))
            for name, make in MODELS.items():
                t = time.perf_counter()
                m = make().fit(X[tr], y[tr])
                fit_s = time.perf_counter() - t
                s = m.decision_function(X[te])
                t = time.perf_counter()
                oof = cross_val_predict(make(), X[tr], y[tr], cv=inner, method="decision_function")
                oof_s = time.perf_counter() - t
                row = {"variant": name, "repeat": rep, "fold": k, "n_train": len(tr), "n_test": len(te), "pos_rate_train": float(y[tr].mean()),
                       **metric_row(y[te], m.predict(X[te]), s), "fit_s": fit_s, "oof_fit_s": oof_s, "oof_roc_auc": roc_auc_score(y[tr], oof)}
                r = ref.loc[(name, rep, k)]
                row["ba_diff_to_final_v2_full"] = row["balanced_accuracy"] - r["balanced_accuracy"]
                row["auc_diff_to_final_v2_full"] = row["roc_auc"] - r["roc_auc"]
                np.savez_compressed(SCORES / f"scores_{name}_r{rep}_f{k}.npz", te_idx=te.astype(np.int32), te_y=y[te].astype(np.int8),
                                    te_score=s.astype(float), tr_idx=tr.astype(np.int32), tr_y=y[tr].astype(np.int8), tr_oof=oof.astype(float))
                pd.DataFrame([{**row, **INFO}]).to_csv(RES / f"thr_{name}_r{rep}_f{k}.csv", index=False)
                print(name, "repeat", rep, "fold", k, f"BA {row['balanced_accuracy']:.4f} (diff to final_v2_full {row['ba_diff_to_final_v2_full']:+.1e}) "
                      f"fit {fit_s:.1f}s oof {oof_s:.1f}s", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [0, 1, 2])
