"""Training-only decision thresholds on all 199,011 clean variants (Step 17). python scripts/summarise_thresholds.py

Without class weights the RBF-SVM was 0.14 points above SP-SVM in balanced accuracy at the default threshold, although SP-SVM
ranks better (ROC-AUC). This asks whether the gap is a matter of the threshold. It reads
results/scores/scores_<method>_r<repeat>_f<fold>.npz (SP-SVM and RBF-SVM from the Colab run of scripts/make_colab_bundle.py
thresholds, the linear models from scripts/run_thresholds_linear.py; no class weights), applies four thresholds to the test
scores of every fold and writes
  results/thr_folds.csv            one row per (method, repeat, fold, rule): threshold, balanced accuracy, macro-F1, MCC, TPR, TNR,
                                   share predicted pathogenic, ROC-AUC (the same for every rule)
  results/thr_summary.csv          mean and sd per (method, rule)
  results/thr_tests.csv            paired Wilcoxon signed-rank tests over the folds both sides have, Holm-corrected in each family
  results/thr_scores_manifest.csv  sha256 of every score file read (the score files are git-ignored)
Rules (the first three use no test label):
  default        score > 0, i.e. predict(); reproduces Step 16 (results/fullk_*) and final_v2_full (checked, differences printed)
  prior          a Platt sigmoid fitted to the out-of-fold training scores; pathogenic if p > the share of pathogenic variants in
                 the training fold (the rule that maximises expected balanced accuracy for calibrated probabilities)
  ba_max_train   the threshold with the highest balanced accuracy on the out-of-fold training scores
  oracle_test    the threshold with the highest balanced accuracy on the test fold itself. NOT an estimate: it looks at the test
                 labels. It is the upper bound of what any single threshold can reach with these scores.
Families of tests (balanced accuracy and MCC):
  rule_<rule>    at that rule: SP-SVM against RBF-SVM, logistic regression and linear SVM; RBF-SVM against logistic regression
  gain_<rule>    every method: the rule against its own default threshold
  vs_balanced    every method at the prior rule against the same method with balanced class weights at the default threshold
                 (results/fullk_folds.csv): does a training-only threshold do what the class weights did?
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "colab"))
from colab_runner import sha256  # noqa: E402
from run_remaining import metric_row  # noqa: E402
from run_spsvm_variants import holm  # noqa: E402
from spsvm.thresholds import ba_max_threshold, platt, predict_at, prior_threshold  # noqa: E402

RES = ROOT / "results"
SCORES = RES / "scores"
METHODS = ["sp_main", "rbf_svm", "logistic_regression", "linear_svm"]
RULES = ["default", "prior", "ba_max_train", "oracle_test"]
PAIRS = [("sp_main", "rbf_svm"), ("sp_main", "logistic_regression"), ("sp_main", "linear_svm"), ("rbf_svm", "logistic_regression")]


def fold_rows(path):
    m = re.fullmatch(r"scores_(.+)_r(\d)_f(\d)", path.stem)
    method, rep, fold = m.group(1), int(m.group(2)), int(m.group(3))
    d = np.load(path)
    y, s, ytr, otr = d["te_y"].astype(int), d["te_score"], d["tr_y"].astype(int), d["tr_oof"]
    a, b = platt(ytr, otr)
    ts = {"default": 0.0, "prior": prior_threshold(ytr, otr), "ba_max_train": ba_max_threshold(ytr, otr), "oracle_test": ba_max_threshold(y, s)}
    rows = []
    for rule, t in ts.items():
        p = predict_at(s, t)
        rows.append({"variant": method, "repeat": rep, "fold": fold, "rule": rule, "threshold": t, **metric_row(y, p, s),
                     "tpr": float(p[y == 1].mean()), "tnr": float(1 - p[y == 0].mean()), "pred_pos_rate": float(p.mean()),
                     "pos_rate_test": float(y.mean()), "pos_rate_train": float(ytr.mean()), "platt_a": a, "platt_b": b,
                     "n_train": len(ytr), "n_test": len(y)})
    return rows


def reference():
    """Default-threshold balanced accuracy of the earlier runs of the same folds."""
    k = pd.concat([pd.read_csv(p) for p in sorted(RES.glob("fullk_*_r[0-9]_f[0-9].csv"))], ignore_index=True)
    lin = pd.concat([pd.read_csv(p) for p in sorted(RES.glob("final_v2_full_r[0-9].csv"))], ignore_index=True)
    return pd.concat([k, lin], ignore_index=True).set_index(["variant", "repeat", "fold"])


def paired(f, a, b, metric, ra, rb):
    sa = f[(f.variant == a) & (f.rule == ra)].set_index(["repeat", "fold"])[metric]
    sb = f[(f.variant == b) & (f.rule == rb)].set_index(["repeat", "fold"])[metric]
    idx = sa.index.intersection(sb.index).sort_values()
    if len(idx) < 5:
        return None
    d = sa.loc[idx].values - sb.loc[idx].values
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(sa.loc[idx].values, sb.loc[idx].values).pvalue)
    return {"variant": a, "rule": ra, "reference": b, "reference_rule": rb, "n_folds": len(idx), "diff": float(d.mean()),
            "folds_better": int((d > 0).sum()), "p_raw": p}


def main():
    files = sorted(SCORES.glob("scores_*_r[0-9]_f[0-9].npz"))
    if not files:
        raise SystemExit(f"no score files in {SCORES}")
    pd.DataFrame([{"file": p.name, "sha256": sha256(p), "bytes": p.stat().st_size} for p in files]).to_csv(RES / "thr_scores_manifest.csv", index=False)
    f = pd.DataFrame([r for p in files for r in fold_rows(p)])
    ref = reference()
    dflt = f[f.rule == "default"].set_index(["variant", "repeat", "fold"])
    diff = (dflt.balanced_accuracy - ref.balanced_accuracy.reindex(dflt.index)).groupby(level=0).agg(lambda x: x.abs().max())
    print("default threshold against the earlier runs of the same folds, largest |BA difference| per method:")
    print(diff.to_string(float_format=lambda x: f"{x:.2e}"))
    f.to_csv(RES / "thr_folds.csv", index=False)

    g = f.groupby(["variant", "rule"])[["balanced_accuracy", "macro_f1", "mcc", "roc_auc", "tpr", "tnr", "pred_pos_rate", "threshold"]].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.reset_index()
    g["n_folds"] = f.groupby(["variant", "rule"]).size().values
    g.to_csv(RES / "thr_summary.csv", index=False)

    bal = pd.read_csv(RES / "fullk_folds.csv")
    bal = bal[bal.variant.str.endswith("_balanced")].assign(rule="default_balanced_weights")
    bal["variant"] = bal.variant.str.removesuffix("_balanced")
    fb = pd.concat([f, bal[["variant", "repeat", "fold", "rule", "balanced_accuracy", "mcc", "roc_auc"]]], ignore_index=True)
    fams = {f"rule_{r}": [(a, b, r, r) for a, b in PAIRS] for r in RULES[:3]}
    fams.update({f"gain_{r}": [(m, m, r, "default") for m in METHODS] for r in ("prior", "ba_max_train")})
    fams["vs_balanced"] = [(m, m, "prior", "default_balanced_weights") for m in METHODS]
    tests = []
    for fam, items in fams.items():
        for metric in ("balanced_accuracy", "mcc"):
            res = [r for r in (paired(fb, a, b, metric, ra, rb) for a, b, ra, rb in items) if r]
            for r, ph in zip(res, holm([r["p_raw"] for r in res])):
                tests.append({"family": fam, "metric": metric, **r, "p_holm": ph})
    t = pd.DataFrame(tests)
    t.to_csv(RES / "thr_tests.csv", index=False)

    print("\nbalanced accuracy (%), mean over folds; oracle_test uses the test labels (upper bound, not an estimate):")
    piv = g.pivot(index="variant", columns="rule", values="balanced_accuracy_mean")[RULES] * 100
    piv["n_folds"] = g.groupby("variant").n_folds.min()
    print(piv.reindex([m for m in METHODS if m in piv.index]).to_string(float_format=lambda x: f"{x:.2f}"))
    print("\nshare predicted pathogenic (test share about 0.30):")
    print(g.pivot(index="variant", columns="rule", values="pred_pos_rate_mean")[RULES].to_string(float_format=lambda x: f"{x:.3f}"))
    if len(t):
        print()
        print(t[t.metric == "balanced_accuracy"].drop(columns="metric").to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
