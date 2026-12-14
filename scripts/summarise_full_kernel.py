"""Summary of the kernel methods on all 199,011 clean variants (Step 16). python scripts/summarise_full_kernel.py

Reads results/fullk_<method>_r<repeat>_f<fold>.csv (scripts/run_full_kernel.py) and the linear models of the same 15 folds
(results/final_v2_full_r*.csv, scripts/run_final.py full; the fold sizes are checked to agree) and writes
  results/fullk_folds.csv     all fold rows
  results/fullk_summary.csv   mean and sd per method over the folds it has, and paired Wilcoxon signed-rank tests over the
                              folds both methods have, Holm-corrected inside each family:
                                balanced     SP-SVM and RBF-SVM with balanced class weights against each other and against the
                                             balanced linear models
                                unweighted   the same without class weights
  results/fullk_tests.csv     the tests, one row per (family, metric, method, reference)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_spsvm_variants import holm  # noqa: E402

RES = ROOT / "results"
METRICS = ["balanced_accuracy", "macro_f1", "mcc", "roc_auc", "fit_s", "predict_s", "n_sv", "coord_correlation"]
FAMILIES = {
    "balanced": [("sp_main_balanced", "rbf_svm_balanced"), ("sp_main_balanced", "logistic_regression_balanced"),
                 ("sp_main_balanced", "linear_svm_balanced"), ("rbf_svm_balanced", "logistic_regression_balanced")],
    "unweighted": [("sp_main", "rbf_svm"), ("sp_main", "logistic_regression"), ("sp_main", "linear_svm"),
                   ("rbf_svm", "logistic_regression")],
}


def main():
    k = pd.concat([pd.read_csv(p) for p in sorted(RES.glob("fullk_*_r[0-9]_f[0-9].csv"))], ignore_index=True)
    lin = pd.concat([pd.read_csv(p) for p in sorted(RES.glob("final_v2_full_r[0-9].csv"))], ignore_index=True)
    sizes = lin.drop_duplicates(["repeat", "fold"]).set_index(["repeat", "fold"])[["n_train", "n_test"]]
    chk = k.join(sizes, on=["repeat", "fold"], rsuffix="_lin")
    bad = chk[(chk.n_train != chk.n_train_lin) | (chk.n_test != chk.n_test_lin)]
    if len(bad):
        raise SystemExit(f"fold sizes differ from the linear runs:\n{bad[['variant', 'repeat', 'fold', 'n_train', 'n_train_lin']]}")
    f = pd.concat([k, lin[lin.variant != "gaussian_nb"]], ignore_index=True)
    f.to_csv(RES / "fullk_folds.csv", index=False)

    cols = [c for c in METRICS if c in f.columns]
    g = f.groupby("variant")[cols].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.reset_index()
    g["n_folds"] = f.groupby("variant").size().values
    tests = []
    for fam, pairs in FAMILIES.items():
        for metric in ("balanced_accuracy", "roc_auc", "mcc"):
            res = []
            for a, b in pairs:
                sa = f[f.variant == a].set_index(["repeat", "fold"])[metric]
                sb = f[f.variant == b].set_index(["repeat", "fold"])[metric]
                idx = sa.index.intersection(sb.index).sort_values()
                if len(idx) < 5:
                    continue
                d = sa.loc[idx].values - sb.loc[idx].values
                p = 1.0 if np.allclose(d, 0) else float(wilcoxon(sa.loc[idx].values, sb.loc[idx].values).pvalue)
                res.append({"family": fam, "metric": metric, "variant": a, "reference": b, "n_folds": len(idx), "diff": float(d.mean()),
                            "folds_better": int((d > 0).sum()), "p_raw": p})
            for r, ph in zip(res, holm([r["p_raw"] for r in res])):
                r["p_holm"] = ph
            tests += res
    t = pd.DataFrame(tests)
    t.to_csv(RES / "fullk_tests.csv", index=False)
    g.to_csv(RES / "fullk_summary.csv", index=False)
    print(g[["variant", "n_folds", "balanced_accuracy_mean", "balanced_accuracy_std", "roc_auc_mean", "mcc_mean", "fit_s_mean",
             "predict_s_mean", "n_sv_mean"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if len(t):
        print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
