"""Summary of the wide-feature study (Step 15). python scripts/summarise_wide.py [subsample]

Reads results/wide_<sub>_k<k>_r<rep>.csv (scripts/run_wide.py) and writes
  results/wide_<sub>_folds.csv     all fold rows (k = 100, 200, 300), plus the 29-feature reference rows of the final benchmark
                                   (same subsample, same 15 folds: sp_main, logistic_regression, rbf_svm; k = 29)
  results/wide_<sub>_summary.csv   mean and sd per (k, method); paired Wilcoxon signed-rank tests over the 15 folds with Holm
                                   correction inside each family:
                                     vs_lr            every method against logistic regression, same k
                                     vs_rbf           every SP-SVM and the one-shot projection against the RBF-SVM, same k
                                     vs_domain        automatic, hybrid and one-stage SP-SVM against the domain-group SP-SVM, same k
                                     vs_k100          every method at k = 200 and 300 against the same method at k = 100
                                     vs_29pred        every method at k = 300 against the main SP-SVM on the 29 features with predictors
                                     pred_gain        300 features + the 8 protein predictors against the same method without them
                                     pred_vs_29       300 features + the 8 protein predictors against the main SP-SVM on the 29 features
  results/wide_<sub>_groups_summary.csv  automatic groups: number of stages, adjusted Rand index (ARI) of the automatic partition
                                   with the five domain families, and stability (mean ARI between the partitions of the 15 folds)
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_spsvm_variants import holm  # noqa: E402

RES = ROOT / "results"
METRICS = ["balanced_accuracy", "macro_f1", "mcc", "roc_auc", "fit_s", "coord_correlation", "n_stages"]
KS = (100, 200, 300)


def paired(a, b):
    d = a - b
    if np.allclose(d, 0):
        return 0.0, 1.0
    return float(d.mean()), float(wilcoxon(a, b).pvalue)


def series(f, k, v, metric):
    return f[(f.k == k) & (f.variant == v)].set_index(["repeat", "fold"]).sort_index()[metric]


def main(sub="10k_seed0"):
    files = [p for p in sorted(RES.glob(f"wide_{sub}_k*_r[0-9]*.csv")) if not p.name.endswith("_groups.csv")]
    f = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    print("files:", [p.name for p in files])
    ref = pd.read_csv(RES / f"final_{sub}_folds.csv", low_memory=False)
    ref = ref[ref["mode"].isin(["core", "robust"]) & ref.variant.isin(["sp_main", "logistic_regression", "rbf_svm"])].copy()
    ref = ref.drop_duplicates(["variant", "repeat", "fold"])
    ref["variant"] = ref.variant.map({"sp_main": "sp_main_29pred", "logistic_regression": "lr_29pred", "rbf_svm": "rbf_svm_29pred"})
    ref["k"] = 29
    f = pd.concat([f, ref[[c for c in ref.columns if c in f.columns or c in ("variant", "k")]]], ignore_index=True)
    f.to_csv(RES / f"wide_{sub}_folds.csv", index=False)

    cols = [c for c in METRICS if c in f.columns]
    g = f.groupby(["k", "variant"])[cols].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.reset_index()
    g["n_folds"] = f.groupby(["k", "variant"]).size().values
    tests = []
    for metric in ("balanced_accuracy", "roc_auc"):
        fams = {}
        have = set(zip(g.k, g.variant))
        for k in KS:
            for v in g[g.k == k].variant:
                if v.endswith("+pred"):   # the 300 features plus the 8 protein predictors: gain over the same method without them
                    if (k, v[:-5]) in have:
                        fams.setdefault(("pred_gain", 0), []).append((k, v, k, v[:-5]))
                    if (29, "sp_main_29pred") in have:  # and against the main SP-SVM on the 29 features
                        fams.setdefault(("pred_vs_29", 0), []).append((k, v, 29, "sp_main_29pred"))
                    continue
                if v != "lr" and (k, "lr") in have:
                    fams.setdefault(("vs_lr", k), []).append((k, v, k, "lr"))
                if (v.startswith("sp_") or v == "oneshot2_logreg") and (k, "rbf_svm") in have:
                    fams.setdefault(("vs_rbf", k), []).append((k, v, k, "rbf_svm"))
                if v.startswith("sp_") and v != "sp_domain" and (k, "sp_domain") in have:
                    fams.setdefault(("vs_domain", k), []).append((k, v, k, "sp_domain"))
                if k != 100 and (100, v) in have:
                    fams.setdefault(("vs_k100", 0), []).append((k, v, 100, v))
                if k == 300 and (29, "sp_main_29pred") in have:
                    fams.setdefault(("vs_29pred", 0), []).append((k, v, 29, "sp_main_29pred"))
        for (fam, _), items in fams.items():
            res = []
            for k, v, k2, v2 in items:
                a, b = series(f, k, v, metric), series(f, k2, v2, metric)
                if len(a) != 15 or len(b) != 15 or not (a.index == b.index).all():
                    continue
                d, p = paired(a.values, b.values)
                res.append({"family": fam, "metric": metric, "k": k, "variant": v, "ref_k": k2, "reference": v2, "diff": d, "p_raw": p})
            for r, ph in zip(res, holm([r["p_raw"] for r in res])):
                r["p_holm"] = ph
            tests += res
    t = pd.DataFrame(tests)
    t.to_csv(RES / f"wide_{sub}_tests.csv", index=False)
    for fam in ("vs_lr", "vs_rbf", "vs_domain", "vs_29pred", "pred_gain", "pred_vs_29"):
        for metric in ("balanced_accuracy", "roc_auc"):
            if t.empty or not ((t.family == fam) & (t.metric == metric)).any():
                continue
            sel = t[(t.family == fam) & (t.metric == metric)][["k", "variant", "diff", "p_holm"]]
            sel = sel.rename(columns={"diff": f"{fam}_diff_{metric}", "p_holm": f"{fam}_p_{metric}"})
            g = g.merge(sel, on=["k", "variant"], how="left")
    g.to_csv(RES / f"wide_{sub}_summary.csv", index=False)
    show = g[[c for c in ["k", "variant", "balanced_accuracy_mean", "balanced_accuracy_std", "roc_auc_mean", "vs_lr_diff_balanced_accuracy",
                          "vs_lr_p_balanced_accuracy", "vs_domain_diff_balanced_accuracy", "vs_domain_p_balanced_accuracy", "fit_s_mean"] if c in g.columns]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # automatic groups: agreement with the domain families and stability across folds
    rows = []
    for p in sorted(RES.glob(f"wide_{sub}_k*_r[0-9]*_groups.csv")):
        gr = pd.read_csv(p)
        for (k, v, rep, fold), h in gr.groupby(["k", "variant", "repeat", "fold"]):
            auto = h[h.auto]
            rows.append({"k": k, "variant": v, "repeat": rep, "fold": fold, "n_stages": h.stage.nunique(), "n_auto": auto.stage.nunique(),
                         "auto_sizes": "|".join(str(n) for n in auto.groupby("stage").size()),
                         "ari_domain": adjusted_rand_score(auto.domain, auto.stage), "first_stage_top_domain": h[h.stage == 0].domain.value_counts().index[0],
                         "_part": dict(zip(auto.feature, auto.stage))})
    if rows:
        gs = pd.DataFrame(rows)
        out = []
        for (k, v), h in gs.groupby(["k", "variant"]):
            parts_ = h["_part"].tolist()
            feats = sorted(parts_[0])
            stab = [adjusted_rand_score([a[x] for x in feats], [b[x] for x in feats]) for a, b in itertools.combinations(parts_, 2)]
            out.append({"k": k, "variant": v, "folds": len(h), "n_stages_mean": h.n_stages.mean(), "n_stages_min": h.n_stages.min(),
                        "n_stages_max": h.n_stages.max(), "ari_domain_mean": h.ari_domain.mean(), "ari_domain_sd": h.ari_domain.std(),
                        "stability_ari_mean": float(np.mean(stab)), "stability_ari_min": float(np.min(stab)),
                        "first_stage_top_domain": h.first_stage_top_domain.value_counts().to_dict(), "auto_sizes_fold0": h.auto_sizes.iloc[0]})
        o = pd.DataFrame(out)
        o.to_csv(RES / f"wide_{sub}_groups_summary.csv", index=False)
        print(o.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main(*sys.argv[1:])
