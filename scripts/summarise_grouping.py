"""Summary of the grouping study (Step 18). python scripts/summarise_grouping.py [sub] [--wide K]   (default 10k_seed0, 29 features)

Reads results/grouping_<sub>_r<repeat>.csv, or results/grouping_<sub>_k<K>_r<repeat>.csv with --wide K (scripts/run_grouping.py),
and writes the following (with _k<K> after <sub> for the wide features)
  results/grouping_<sub>_folds.csv     one row per (variant, repeat, fold); random partitions averaged over their draws
                                       (balanced_accuracy_draw_sd: the spread between draws in that fold)
  results/grouping_<sub>_summary.csv   per variant: mean and sd of balanced accuracy, ROC-AUC, MCC, macro-F1; number of stages;
                                       ARI of the partition with the families; share of folds whose partition is the hand-made
                                       reference (C | A+P, or the five domains with --wide) or C | A | P; stability (mean ARI between the partitions of every pair of
                                       folds; not for random partitions); the most frequent family composition and its share
  results/grouping_<sub>_tests.csv     paired Wilcoxon signed-rank tests over the folds, Holm-corrected within each family:
                                         vs_sp_main   every variant against the hand-made reference (sp_main = C | A+P; with
                                                      --wide: sp_domain, the five domains)
                                         vs_lr        every variant against logistic regression on all 29 features
                                         vs_random    every rule against the random partitions of the same shape (k groups,
                                                      or at most s features per group), averaged over the draws
Check: the variants that were run before are compared with the earlier rows of the same folds; they must agree. 29 features:
sp_main, sp_3stage, sp_1stage, logistic_regression against results/final_<sub>_*_r*.csv. Wide: sp_domain, sp_1stage,
logistic_regression (lr), auto_both_k2/k3/k5 (sp_auto2/3/5) against results/wide_<sub>_k<K>_r*.csv (Step 15).

--dc (Step 19, dynamic clustering, scripts/run_grouping.py --dc): reads the new rows (..._r<repeat>_dc*.csv) together with the
Step 18 rows of the same folds (references, random partitions, the similarity rules), and writes ..._dc_folds.csv,
..._dc_summary.csv and ..._dc_tests.csv; the Step 18 files are not touched. Tests (Holm within each family and metric, DC
variants only): vs_sp_main, vs_lr; vs_random (dc_k/dc_size against random partitions of the same shape, dcs/dcc against
every family split into random halves, rand_<prior>_n2); vs_similarity (dc_k/dc_size against the Step 15 rule auto_both of
the same shape); vs_prior (dcs/dcc_fam against C | A | P); beta (beta 4 against 2); objective (compact against separation);
centre (plain mean against Eq. 12). Extra summary columns: share_3fam (partition = C | A | P), share_AP (A and P are separate
stages), runaway (largest |prototype| of the Eq. 12 runs; profiles lie in [0, 1]), the most frequent n_sub.
"""
import argparse
import itertools
import re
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
METRICS = ["balanced_accuracy", "roc_auc", "mcc", "macro_f1"]


def part_labels(partition, index):
    lab = np.empty(len(index), int)
    for k, stage in enumerate(partition.split(" | ")):
        for f in stage.split(";"):
            lab[index[f]] = k
    return lab


def shape_of(variant):
    m = re.search(r"_(k\d+|size\d+)$", variant)
    return m.group(1) if m else {"sp_main": "k2", "sp_3stage": "k3", "sp_domain": "k5"}.get(variant)


def check_against_earlier(f, sub, wide):
    if wide is None:
        files = sorted(RES.glob(f"final_{sub}_*_r[0-9].csv"))
        names = {"d6_1stage": "sp_1stage"}
    else:
        files = [p for p in sorted(RES.glob(f"wide_{sub}_k{wide}_r[0-9]*.csv")) if not p.stem.endswith("_groups")]
        names = {"lr": "logistic_regression", "sp_auto2": "auto_both_k2", "sp_auto3": "auto_both_k3", "sp_auto5": "auto_both_k5"}
    if not files:
        print("no earlier rows for", sub, "(check skipped)")
        return
    ref = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    ref["variant"] = ref.variant.replace(names)
    ref = ref.drop_duplicates(["variant", "repeat", "fold"]).set_index(["variant", "repeat", "fold"]).balanced_accuracy
    mine = f[f.draw == 0].set_index(["variant", "repeat", "fold"]).balanced_accuracy
    both = mine.index.intersection(ref.index)
    d = (mine.loc[both] - ref.loc[both]).abs()
    print(f"check against the earlier runs: {len(both)} fold rows ({', '.join(sorted(set(both.get_level_values(0))))}), "
          f"largest |BA difference| {d.max():.2e}")


def paired(f, a, b, metric):
    sa = f[f.variant == a].set_index(["repeat", "fold"])[metric]
    sb = f[f.variant == b].set_index(["repeat", "fold"])[metric]
    idx = sa.index.intersection(sb.index).sort_values()
    if len(idx) < 5:
        return None
    d = sa.loc[idx].values - sb.loc[idx].values
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(sa.loc[idx].values, sb.loc[idx].values).pvalue)
    return {"variant": a, "reference": b, "n_folds": len(idx), "diff": float(d.mean()), "folds_better": int((d > 0).sum()), "p_raw": p}


def main(sub, wide=None):
    stem = f"grouping_{sub}" + ("" if wide is None else f"_k{wide}")
    main_ref = "sp_main" if wide is None else "sp_domain"
    files = sorted(RES.glob(f"{stem}_r[0-9].csv"))
    if not files:
        raise SystemExit(f"no results/{stem}_r*.csv")
    raw = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    check_against_earlier(raw, sub, wide)
    num = METRICS + ["fit_s", "n_stages", "ari_family"]
    f = raw.groupby(["variant", "repeat", "fold"], as_index=False)[num].mean()
    sd = raw.groupby(["variant", "repeat", "fold"]).balanced_accuracy.std().rename("balanced_accuracy_draw_sd")
    f = f.join(sd, on=["variant", "repeat", "fold"])
    f.to_csv(RES / f"{stem}_folds.csv", index=False)

    g = f.groupby("variant")[METRICS].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.join(f.groupby("variant")[["n_stages", "ari_family", "fit_s"]].mean()).join(f.groupby("variant").size().rename("n_folds"))
    sp = raw[raw.partition.notna()]
    extra = []
    for v, h in sp.groupby("variant"):
        truth = lambda s: s.map(lambda x: str(x) == "True")  # read back from CSV as bools or strings
        row = {"variant": v, "share_main": truth(h.is_main).mean(), "share_3fam": truth(h.is_3fam).mean()}
        comp = h.composition.map(lambda s: " | ".join(sorted(s.split(" | "))))  # stage order ignored
        vc = comp.value_counts()
        row.update(composition_mode=vc.index[0], composition_mode_share=vc.iloc[0] / len(h))
        if not v.startswith("random_"):
            index = {name: i for i, name in enumerate(sorted(re.split(r";| \| ", h.partition.iloc[0])))}
            labs = [part_labels(p, index) for p in h.sort_values(["repeat", "fold"]).partition]
            row["stability_ari"] = float(np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(labs, 2)])) if len(labs) > 1 else np.nan
        extra.append(row)
    g = g.join(pd.DataFrame(extra).set_index("variant")).reset_index()
    g.to_csv(RES / f"{stem}_summary.csv", index=False)

    variants = sorted(f.variant.unique())
    fams = {"vs_sp_main": [(v, main_ref) for v in variants if v != main_ref],
            "vs_lr": [(v, "logistic_regression") for v in variants if v != "logistic_regression"],
            "vs_random": [(v, f"random_{shape_of(v)}") for v in variants
                          if not v.startswith("random_") and shape_of(v) and f"random_{shape_of(v)}" in variants]}
    tests = []
    for fam, pairs in fams.items():
        for metric in ("balanced_accuracy", "roc_auc"):
            res = [r for r in (paired(f, a, b, metric) for a, b in pairs) if r]
            for r, ph in zip(res, holm([r["p_raw"] for r in res])):
                tests.append({"family": fam, "metric": metric, **r, "p_holm": ph})
    t = pd.DataFrame(tests)
    t.to_csv(RES / f"{stem}_tests.csv", index=False)

    show = g.copy()
    for fam, ref in (("vs_sp_main", "main"), ("vs_lr", "lr")):
        sel = t[(t.family == fam) & (t.metric == "balanced_accuracy")].set_index("variant")
        show[f"vs_{ref}"] = show.variant.map(sel["diff"] * 100)
        show[f"p_{ref}"] = show.variant.map(sel.p_holm)
    show["balanced_accuracy_mean"] *= 100
    cols = ["variant", "balanced_accuracy_mean", "roc_auc_mean", "vs_main", "p_main", "vs_lr", "p_lr", "n_stages", "ari_family",
            "share_main", "stability_ari", "composition_mode", "composition_mode_share"]
    pd.set_option("display.width", 250)
    print(show.sort_values("balanced_accuracy_mean", ascending=False)[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    vr = t[(t.family == "vs_random") & (t.metric == "balanced_accuracy")]
    print("\nagainst random partitions of the same shape (balanced accuracy):")
    print(vr[["variant", "reference", "diff", "folds_better", "p_holm"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def dc_pairs(variants, wide):
    """Test families of the DC study: {family: [(variant, reference)]}."""
    dc = [v for v in variants if v.startswith(("dc_", "dcs_", "dcc_"))]
    main_ref = "sp_main" if wide is None else "sp_domain"
    fams = {"vs_sp_main": [(v, main_ref) for v in dc], "vs_lr": [(v, "logistic_regression") for v in dc],
            "vs_random": [], "vs_similarity": [], "vs_prior": [], "beta": [], "objective": [], "centre": [],
            "rand_vs_sp_main": [(v, main_ref) for v in variants if v.startswith("rand_")]}  # random halves, own Holm family
    for v in dc:
        base = re.sub(r"_b[0-9.]+$", "", v)
        m = re.match(r"dc_(k\d+|size\d+)$", base)
        if m:
            fams["vs_random"].append((v, f"random_{m.group(1)}"))
            fams["vs_similarity"].append((v, f"auto_both_{m.group(1)}"))
        m = re.match(r"dc[sc]_(\w+?)_n2(_mean)?$", base)
        if m:
            fams["vs_random"].append((v, f"rand_{m.group(1)}_n2"))
        if wide is None and re.match(r"dc[sc]_fam_", v):
            fams["vs_prior"].append((v, "sp_3stage"))
        if v != base:
            fams["beta"].append((v, base))
        if v.startswith("dcc_"):
            fams["objective"].append((v, "dcs_" + v[4:]))
        if v.endswith("_mean"):
            fams["centre"].append((v, v[: -len("_mean")]))
    return {k: [(a, b) for a, b in pairs if a in variants and b in variants] for k, pairs in fams.items()}


def main_dc(sub, wide=None):
    stem = f"grouping_{sub}" + ("" if wide is None else f"_k{wide}")
    old = sorted(RES.glob(f"{stem}_r[0-9].csv"))
    new = sorted(RES.glob(f"{stem}_r[0-9]_dc*.csv"))
    if not new:
        raise SystemExit(f"no results/{stem}_r*_dc*.csv")
    raw = pd.concat([pd.read_csv(p) for p in old + new], ignore_index=True)
    dup = raw.duplicated(["variant", "repeat", "fold", "draw"]).sum()
    if dup:
        raise SystemExit(f"{dup} duplicated (variant, repeat, fold, draw) rows")
    num = METRICS + ["fit_s", "n_stages", "ari_family"]
    f = raw.groupby(["variant", "repeat", "fold"], as_index=False)[num].mean()
    sd = raw.groupby(["variant", "repeat", "fold"]).balanced_accuracy.std().rename("balanced_accuracy_draw_sd")
    f = f.join(sd, on=["variant", "repeat", "fold"])
    f.to_csv(RES / f"{stem}_dc_folds.csv", index=False)

    g = f.groupby("variant")[METRICS].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.join(f.groupby("variant")[["n_stages", "ari_family", "fit_s"]].mean()).join(f.groupby("variant").size().rename("n_folds"))
    extra = []
    truth = lambda s: s.map(lambda x: str(x) == "True")
    for v, h in raw[raw.partition.notna()].groupby("variant"):
        stages = h.composition.map(lambda s: set(s.split(" | ")))
        row = {"variant": v, "share_main": truth(h.is_main).mean(), "share_3fam": truth(h.is_3fam).mean(),
               "share_AP": stages.map(lambda s: "A12" in s and "P8" in s).mean() if wide is None else np.nan}
        vc = h.composition.map(lambda s: " | ".join(sorted(s.split(" | ")))).value_counts()
        row.update(composition_mode=vc.index[0], composition_mode_share=vc.iloc[0] / len(h))
        if "dc_runaway" in h and h.dc_runaway.notna().any():
            row["runaway_max"] = float(h.dc_runaway.max())
            row["runaway_share_gt2"] = float((h.dc_runaway > 2).mean())
        if "dc_n_sub" in h and h.dc_n_sub.notna().any():
            row["n_sub_mode"] = h.dc_n_sub.astype(str).value_counts().index[0]
        if not v.startswith(("random_", "rand_")):
            index = {name: i for i, name in enumerate(sorted(re.split(r";| \| ", h.partition.iloc[0])))}
            labs = [part_labels(p, index) for p in h.sort_values(["repeat", "fold"]).partition]
            row["stability_ari"] = float(np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(labs, 2)])) if len(labs) > 1 else np.nan
        extra.append(row)
    g = g.join(pd.DataFrame(extra).set_index("variant")).reset_index()
    g.to_csv(RES / f"{stem}_dc_summary.csv", index=False)

    tests = []
    for fam, pairs in dc_pairs(sorted(set(f.variant)), wide).items():  # sorted: the same row order in every run
        for metric in ("balanced_accuracy", "roc_auc"):
            res = [r for r in (paired(f, a, b, metric) for a, b in pairs) if r]
            for r, ph in zip(res, holm([r["p_raw"] for r in res])):
                tests.append({"family": fam, "metric": metric, **r, "p_holm": ph})
    t = pd.DataFrame(tests)
    t.to_csv(RES / f"{stem}_dc_tests.csv", index=False)

    show = g[g.variant.str.match(r"(dc_|dcs_|dcc_|sp_|logistic|rand_)")].copy()
    for fam, ref in (("vs_sp_main", "main"), ("vs_lr", "lr")):
        sel = t[(t.family == fam) & (t.metric == "balanced_accuracy")].set_index("variant")
        show[f"vs_{ref}"] = show.variant.map(sel["diff"] * 100)
        show[f"p_{ref}"] = show.variant.map(sel.p_holm)
    show["balanced_accuracy_mean"] *= 100
    cols = ["variant", "balanced_accuracy_mean", "roc_auc_mean", "vs_main", "p_main", "vs_lr", "p_lr", "n_stages", "ari_family",
            "share_3fam", "share_AP", "stability_ari", "composition_mode", "composition_mode_share"]
    pd.set_option("display.width", 250)
    print(show.sort_values("balanced_accuracy_mean", ascending=False)[[c for c in cols if c in show]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for fam in ("vs_random", "vs_similarity", "vs_prior", "beta", "objective", "centre"):
        sel = t[(t.family == fam) & (t.metric == "balanced_accuracy")]
        if len(sel):
            print(f"\n{fam} (balanced accuracy):")
            print(sel[["variant", "reference", "diff", "folds_better", "p_holm"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sub", nargs="?", default="10k_seed0")
    ap.add_argument("--wide", type=int, default=None)
    ap.add_argument("--dc", action="store_true", help="Step 19: the dynamic-clustering study (writes ..._dc_*.csv)")
    a = ap.parse_args()
    (main_dc if a.dc else main)(a.sub, a.wide)
