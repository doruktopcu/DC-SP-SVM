"""Merge and summarise the final benchmark (scripts/run_final.py). python scripts/summarise_final.py

For every subsample with results: results/final_<sub>_folds.csv (all fold rows, column `mode`) and results/final_<sub>_summary.csv
(mean and sd per mode and variant; paired Wilcoxon signed-rank tests over the 15 folds with Holm correction inside a family):
  family "baseline":  each baseline vs MAIN (sp_main), the comparison the brief asks for
  family "ablation":  each design variant vs its reference (sp_main for *_main_* variants and the stage-size study, sp_3stage for
                      *_3stage_* variants and the group orders)
On 10k_seed0 the nested choices of run_standard.py (same folds; checked below) are added as mode "std".
Calibration: results/final_<sub>_calib_summary.csv; timing: results/final_<sub>_timing_summary.csv.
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
METRICS = ["balanced_accuracy", "macro_f1", "mcc", "roc_auc", "coord_correlation", "fit_s"]
MODES = ["core", "extra", "order", "tuned", "leak", "robust", "full"]
BASELINE_NAMES = {"logistic_regression", "linear_svm", "rbf_svm", "gaussian_nb", "pca2_rbf", "pca3_rbf", "pls2_rbf", "pls3_rbf", "lda1_rbf",
                  "oneshot2_rbf", "oneshot3_rbf", "svm_rfe_2", "svm_rfe_3", "svm_rfe_10", "logistic_regression_tuned", "linear_svm_tuned", "rbf_svm_tuned",
                  "oneshot2_logreg", "oneshot3_logreg", "pls2_logreg", "pca2_logreg", "lda1_logreg"}


def reference(v):
    if v in BASELINE_NAMES:
        return "sp_main", "baseline"
    if v == "sp_main":
        return None, None
    if v == "sp_3stage":
        return "sp_main", "ablation"
    if "_3stage" in v or v.startswith("d3_order_"):
        return "sp_3stage", "ablation"
    return "sp_main", "ablation"


def paired(a, b):
    d = a - b
    if np.allclose(d, 0):
        return 0.0, 1.0
    return float(d.mean()), float(wilcoxon(a, b).pvalue)


def summarise(sub):
    parts = []
    for mode in MODES:
        files = sorted(RES.glob(f"final_{sub}_{mode}_r[0-9].csv"))
        if files:
            parts.append(pd.concat([pd.read_csv(f) for f in files]).assign(mode=mode))
    if not parts:
        return
    f = pd.concat(parts, ignore_index=True)
    if sub == "10k_seed0" and (RES / "std_10k_seed0_folds.csv").exists():
        s = pd.read_csv(RES / "std_10k_seed0_folds.csv")
        a = s[s.variant == "rbf_svm_29"].set_index(["repeat", "fold"]).sort_index().balanced_accuracy
        b = f[(f["mode"] == "core") & (f.variant == "rbf_svm")].set_index(["repeat", "fold"]).sort_index().balanced_accuracy
        if len(a) == len(b) == 15:
            assert np.allclose(a.values, b.values), "run_standard.py and run_final.py folds differ"
            print("folds identical to run_standard.py (RBF-SVM rows equal on all 15 folds)")
            keep = s[s.variant.isin(["nested_partition_choice", "gamma_nested_choice", "2_stages_C_APS", "3_stages_C_AP_S", "4_stages_C_A_P_S"])]
            f = pd.concat([f, keep.assign(mode="std")], ignore_index=True)
    f.to_csv(RES / f"final_{sub}_folds.csv", index=False)

    cols = [c for c in METRICS if c in f.columns]
    g = f.groupby(["mode", "variant"])[cols].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.reset_index()
    g["n_folds"] = f.groupby(["mode", "variant"]).size().values
    paired_modes = {"core", "extra", "order", "tuned", "std", "robust"}
    for metric in ["balanced_accuracy", "roc_auc"]:
        fam = {}
        for _, r in g.iterrows():
            if r["mode"] not in paired_modes:
                continue
            ref, family = reference(r.variant)
            if ref is None:
                continue
            ref_mode = "robust" if r["mode"] == "robust" else "core"
            v = f[(f["mode"] == r["mode"]) & (f.variant == r.variant)].set_index(["repeat", "fold"]).sort_index()[metric]
            w = f[(f["mode"] == ref_mode) & (f.variant == ref)].set_index(["repeat", "fold"]).sort_index()[metric]
            if len(v) != len(w) or len(v) < 5 or not (v.index == w.index).all():
                continue
            d, p = paired(v.values, w.values)
            fam.setdefault((family, r["mode"] == "robust"), []).append((r.name, ref, d, p))
        for key, items in fam.items():
            for (i, ref, d, p), ph in zip(items, holm([x[3] for x in items])):
                g.loc[i, "reference"] = ref
                g.loc[i, "family"] = key[0]
                g.loc[i, f"diff_{metric}"] = d
                g.loc[i, f"p_raw_{metric}"] = p
                g.loc[i, f"p_holm_{metric}"] = ph
    if "chosen" in f.columns:
        ch = f.dropna(subset=["chosen"]).groupby(["mode", "variant"]).chosen.agg(lambda s: "; ".join(f"{k} x{v}" for k, v in s.value_counts().items()))
        g = g.merge(ch.rename("chosen_counts").reset_index(), on=["mode", "variant"], how="left")
    if "order" in f.columns:
        oc = f.dropna(subset=["order"]).groupby(["mode", "variant"]).order.agg(lambda s: "; ".join(f"{k} x{v}" for k, v in s.value_counts().items()))
        g = g.merge(oc.rename("order_counts").reset_index(), on=["mode", "variant"], how="left")
    g.round(6).to_csv(RES / f"final_{sub}_summary.csv", index=False)
    show = ["mode", "variant", "balanced_accuracy_mean", "balanced_accuracy_std", "roc_auc_mean", "diff_balanced_accuracy", "p_holm_balanced_accuracy", "diff_roc_auc", "p_holm_roc_auc"]
    print(f"== {sub}")
    print(g[[c for c in show if c in g.columns]].round(4).to_string(index=False))

    files = sorted(RES.glob(f"final_{sub}_calib_r[0-9].csv"))
    if files:
        c = pd.concat([pd.read_csv(x) for x in files], ignore_index=True)
        c.to_csv(RES / f"final_{sub}_calib_folds.csv", index=False)
        s = c.groupby("method")[["brier", "log_loss", "ece", "roc_auc", "balanced_accuracy"]].agg(["mean", "std"])
        s.columns = [f"{a}_{b}" for a, b in s.columns]
        s = s.reset_index()
        ref = c[c.method == "sp_main"].set_index(["repeat", "fold"]).sort_index()
        items = []
        for m in s.method:
            if m == "sp_main":
                continue
            v = c[c.method == m].set_index(["repeat", "fold"]).sort_index()
            items.append((m,) + paired(v.brier.values, ref.brier.values))
        for (m, d, p), ph in zip(items, holm([x[2] for x in items])):
            s.loc[s.method == m, "diff_brier_vs_sp_main"] = d
            s.loc[s.method == m, "p_holm_brier"] = ph
        s.round(6).to_csv(RES / f"final_{sub}_calib_summary.csv", index=False)
        print(s.round(4).to_string(index=False))
        pooled = sorted(RES.glob(f"final_{sub}_calib_pooled_r[0-9].csv.gz"))
        if pooled:
            pd.concat([pd.read_csv(x) for x in pooled]).to_csv(RES / f"final_{sub}_calib_pooled.csv.gz", index=False, compression="gzip")
            for x in pooled:
                x.unlink()

    files = sorted(RES.glob(f"final_{sub}_timing_r[0-9].csv"))
    if files:
        t = pd.concat([pd.read_csv(x) for x in files])
        t.groupby("variant")[["fit_s", "predict_s"]].median().reset_index().round(4).to_csv(RES / f"final_{sub}_timing_summary.csv", index=False)


if __name__ == "__main__":
    subs = sorted({"_".join(p.name[len("final_"):].split("_")[:-2]) for p in RES.glob("final_*_r[0-9].csv")})
    for s in subs:
        summarise(s)
