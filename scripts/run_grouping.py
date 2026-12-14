"""How should the features be split into stages? A grouping study (Step 18).

  python scripts/run_grouping.py <repeat> [--sub 10k_seed0] [--wide K] [--n-groups ...] [--group-size ...]
                                          [--similarity both values missing interaction] [--random n] [--folds ...]

Every rule below sees only the training fold (inside SequentialProjectionSVM.fit, or before it on the training rows), so the
test fold never informs a partition. The group sizes and numbers are inputs (--n-groups: number of groups, sizes free;
--group-size: at most that many features per group, ceil(p / size) groups).

Two feature sets:
  default     the 29 audited features of the final benchmark (scripts/run_final.py: clean_<sub>, folds
              StratifiedGroupKFold(5, shuffle, random_state=repeat) on genes) with the main SP-SVM settings (RBF stages, 5-fold
              gene-grouped cross-fitting, linear-SVM second coordinate, d = 2, median imputation with missing indicators,
              logistic final). Families C (conservation, 9), A (allele frequency, 12), P (protein predictors, 8).
              Defaults: --n-groups 2 3, --group-size 10 15, --random 5. Output results/grouping_<sub>_r<repeat>.csv.
  --wide K    the first K of the 322 wide features without predictor scores (Step 15, scripts/run_wide.py load: same rows and
              folds), with the Step 15 settings (no per-column missing indicators: per-source "absent" indicators are
              features; median imputation; automatic groups merge clusters below 5 columns). Families: the five domains
              (conservation C, population frequency Pop, substitution S, protein annotation Prot, regulatory/genomic context R).
              Defaults: --n-groups 2 3 5, --group-size 50 100, --random 3. Output results/grouping_<sub>_k<K>_r<repeat>.csv.

Variants:
  sp_main, sp_3stage (29 features)   the hand-made families C | A+P (the main SP-SVM) and C | A | P
  sp_domain (wide)                   the five domains in the order of Step 15
  sp_1stage                          one stage of all features
  logistic_regression                all features (reference)
  auto_<kind>_k<k>                   automatic groups (spsvm.auto_groups), similarity <kind>, k groups, stage order by strength
  auto_<kind>_size<s>                the same with at most s features per group
       kinds: both (max of value and missingness correlation, the Step 15 rule), values, missing, interaction (supervised:
       pairs whose product explains what an additive logistic model misses; a stage passes only two numbers on, so such
       pairs lose their joint evidence when they are split)
  chunks_size<s>                     consecutive blocks of s features in family order, as the pilot's "stages of 10 features"
  random_k<k>, random_size<s>        random partitions of the same shape, in random stage order, --random draws per fold (the
                                     null baseline: does the rule matter at all?)
One row per (variant, fold, draw): metrics, the partition (feature names per stage), its family composition, the adjusted Rand
index (ARI) with the families, and whether it is the hand-made reference partition. Summary: scripts/summarise_grouping.py.

--dc (Step 19): instead of the variants above, groups by dynamic clustering with adaptive distances (spsvm.dc_groups, after
Sabri et al. 2024), for every --beta (default 2 4; suffix _b<beta> unless beta = 2). Output ..._r<repeat>_dc.csv; the reference
rows (sp_main, sp_3stage, sp_domain, sp_1stage, logistic regression, random_k/size, auto_*) are the Step 18 rows of the same folds.
  dc_k<k>, dc_size<s>                  free mode: all features into k groups, or at most s per group (same shapes as auto_*)
  dcs_<prior>_n2, dcs_<prior>_sil      within-family mode (Sabri et al. Eqs. 7-20): every a priori group split into 2 hidden
                                       subgroups, or into a number chosen by the silhouette (whole if below 0.25); priors: main
                                       (C | A+P) and fam (C | A | P), or dom (the five domains, --wide)
  dcc_<prior>_n2, dcc_<prior>_sil      the same with the compact objective (adaptive DC inside every family, no separation term)
  dcs_<first prior>_n2_mean            the same with plain-mean prototypes instead of Eq. 12 (beta 2 only)
  rand_<prior>_n2                      null: every a priori group split into two random halves (--random draws)
Python 3.12.1 / scikit-learn 1.6.0.
"""
import argparse
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.auto_groups import KINDS  # noqa: E402
from spsvm.baselines import _prep  # noqa: E402
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from spsvm.feature_groups import GROUPS  # noqa: E402
from run_final import INFO, folds, load  # noqa: E402
from run_remaining import metric_row, score_of  # noqa: E402
from run_spsvm_variants import CAP  # noqa: E402

RES = ROOT / "results"
WIDE_CODES = {"conservation": "C", "population": "Pop", "substitution": "S", "protein_annotation": "Prot", "regulatory_context": "R"}


class Setup:
    """Feature set, families, hand-made reference partitions and model settings of one study."""

    def __init__(self, sub, wide=None):
        self.wide = wide
        if wide is None:
            df, self.X, self.y, self.genes = load(sub)
            del df
            self.feats = [c for g in CAP for c in GROUPS[g]]
            self.family = np.array(["C"] * 9 + ["A"] * 12 + ["P"] * 8)
            self.codes = {"C": "C", "A": "A", "P": "P"}
            C_, A_, P_ = list(range(0, 9)), list(range(9, 21)), list(range(21, 29))
            self.refs = {"sp_main": [C_, A_ + P_], "sp_3stage": [C_, A_, P_]}
            self.main = "sp_main"
            self.sp_kw, self.min_size = {}, 1
            self.lr = lambda: make_pipeline(*_prep(), LogisticRegression(max_iter=2000))
            self.out = RES / f"grouping_{sub}_r{{rep}}{{tag}}.csv"
        else:
            from run_wide import DOMAIN, load as load_wide
            self.X, self.y, self.genes, self.feats, self.family = load_wide(wide, sub)
            self.codes = WIDE_CODES
            self.refs = {"sp_domain": [list(np.flatnonzero(self.family == g)) for g in DOMAIN if (self.family == g).any()]}
            self.main = "sp_domain"
            self.sp_kw, self.min_size = {"add_indicator": False}, 5
            self.lr = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=5000))
            self.out = RES / f"grouping_{sub}_k{wide}_r{{rep}}{{tag}}.csv"
        self.priors = {"main": self.refs["sp_main"], "fam": self.refs["sp_3stage"]} if wide is None else {"dom": self.refs["sp_domain"]}
        self.p = self.X.shape[1]
        names = list(self.codes)
        self.order = sorted(range(self.p), key=lambda i: (names.index(self.family[i]), i))  # family order, for chunks

    def sp(self, groups=None, auto=None, rep=0):
        return SequentialProjectionSVM([] if groups is None else groups, auto_group=auto, final="logreg", random_state=rep, **self.sp_kw)

    def labels(self, groups):
        lab = np.empty(self.p, int)
        for k, g in enumerate(groups):
            lab[list(g)] = k
        return lab

    def composition(self, groups):
        """Family make-up of every stage, e.g. 'C9 | A12 P8'."""
        out = []
        for g in groups:
            fam = self.family[list(g)]
            out.append(" ".join(f"{self.codes[f]}{int((fam == f).sum())}" for f in self.codes if (fam == f).any()))
        return " | ".join(out)


def same(groups, ref):
    return {frozenset(g) for g in groups} == {frozenset(g) for g in ref}


def random_partition(p, n_groups, rng):
    perm = rng.permutation(p)
    return [sorted(map(int, c)) for c in np.array_split(perm, n_groups)]


def halves(prior, rng):
    """Every a priori group split into two random halves (stage order within a group random)."""
    out = []
    for g in prior:
        for half in random_partition(len(g), min(2, len(g)), rng):
            out.append([g[i] for i in half])
    return out


def dc_variants(S, args, rep, fold):
    """Step 19 variants (dynamic clustering, spsvm.dc_groups) and their within-family random null."""
    v = []
    for beta in args.beta:
        b = "" if beta == 2 else f"_b{beta:g}"
        base = {"method": "dc", "beta": float(beta), "min_size": S.min_size}
        for k in args.n_groups:
            v.append((f"dc_k{k}{b}", 0, "sp", lambda k=k, base=base: S.sp(auto={**base, "n_groups": k}, rep=rep)))
        for s in args.group_size:
            v.append((f"dc_size{s}{b}", 0, "sp", lambda s=s, base=base: S.sp(auto={**base, "group_size": s}, rep=rep)))
        for name, prior in S.priors.items():
            for sub in (2, "silhouette"):
                tag = "n2" if sub == 2 else "sil"
                for obj, code in (("separation", "dcs"), ("compact", "dcc")):
                    v.append((f"{code}_{name}_{tag}{b}", 0, "sp", lambda prior=prior, sub=sub, base=base, obj=obj:
                              S.sp(auto={**base, "prior": prior, "n_sub": sub, "objective": obj}, rep=rep)))
    first, first_prior = next(iter(S.priors.items()))
    if 2 in args.beta:
        v.append((f"dcs_{first}_n2_mean", 0, "sp", lambda prior=first_prior: S.sp(
            auto={"method": "dc", "prior": prior, "n_sub": 2, "centre": "mean", "min_size": S.min_size}, rep=rep)))
    for code, (name, prior) in enumerate(S.priors.items()):
        for d in range(args.random):
            rng = np.random.default_rng([rep, fold, 100 + code, d])
            v.append((f"rand_{name}_n2", d, "sp", lambda prior=prior, rng=rng: S.sp(halves(prior, rng), rep=rep)))
    return v


def variants(S, args, rep, fold):
    """(name, draw, kind, builder): builder() -> model."""
    if args.dc:
        return dc_variants(S, args, rep, fold)
    v = [(name, 0, "sp", lambda g=g: S.sp(g, rep=rep)) for name, g in S.refs.items()]
    v += [("sp_1stage", 0, "sp", lambda: S.sp([list(range(S.p))], rep=rep)),
          ("logistic_regression", 0, "base", S.lr)]
    for kind in args.similarity:
        for k in args.n_groups:
            v.append((f"auto_{kind}_k{k}", 0, "sp", lambda kind=kind, k=k: S.sp(auto={"n_groups": k, "similarity": kind, "min_size": S.min_size}, rep=rep)))
        for s in args.group_size:
            v.append((f"auto_{kind}_size{s}", 0, "sp", lambda kind=kind, s=s: S.sp(auto={"group_size": s, "similarity": kind, "min_size": S.min_size}, rep=rep)))
    for s in args.group_size:
        v.append((f"chunks_size{s}", 0, "sp", lambda s=s: S.sp([S.order[i:i + s] for i in range(0, S.p, s)], rep=rep)))
    shapes = [(f"random_k{k}", k) for k in args.n_groups] + [(f"random_size{s}", math.ceil(S.p / s)) for s in args.group_size]
    for code, (name, k) in enumerate(shapes):
        for d in range(args.random):
            rng = np.random.default_rng([rep, fold, code, d])
            v.append((name, d, "sp", lambda k=k, rng=rng: S.sp(random_partition(S.p, k, rng), rep=rep)))
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repeat", type=int)
    ap.add_argument("--sub", default="10k_seed0")
    ap.add_argument("--wide", type=int, default=None, help="use the first K wide features (Step 15) instead of the 29")
    ap.add_argument("--n-groups", type=int, nargs="*", default=None, help="default 2 3 (29 features) or 2 3 5 (wide)")
    ap.add_argument("--group-size", type=int, nargs="*", default=None, help="default 10 15 (29 features) or 50 100 (wide)")
    ap.add_argument("--similarity", nargs="*", default=list(KINDS), choices=KINDS)
    ap.add_argument("--random", type=int, default=None, help="random partitions per shape and fold (default 5, wide 3)")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4], help="outer folds to run (default all five)")
    ap.add_argument("--tag", default="", help="suffix of the output file, e.g. for a quick test")
    ap.add_argument("--dc", action="store_true", help="Step 19: dynamic-clustering groups only (output tag _dc)")
    ap.add_argument("--beta", type=float, nargs="*", default=[2.0, 4.0], help="--dc: weight exponents (default 2 4)")
    args = ap.parse_args()
    if args.dc:
        args.tag = "_dc" + args.tag
    wide = args.wide is not None
    args.n_groups = args.n_groups if args.n_groups is not None else ([2, 3, 5] if wide else [2, 3])
    args.group_size = args.group_size if args.group_size is not None else ([50, 100] if wide else [10, 15])
    args.random = args.random if args.random is not None else (3 if wide else 5)
    if any(s < 1 for s in args.group_size) or any(k < 1 for k in args.n_groups):
        raise SystemExit("group sizes and numbers must be at least 1")
    S = Setup(args.sub, args.wide)
    X, y, genes = S.X, S.y, S.genes
    rows, out = [], Path(str(S.out).format(rep=args.repeat, tag=args.tag))
    for k, (tr, te) in folds(X, y, genes, args.repeat):
        if k not in args.folds:
            continue
        for name, draw, kind, build in variants(S, args, args.repeat, k):
            m = build()
            t = time.perf_counter()
            if kind == "sp":
                m.fit(X[tr], y[tr], groups=genes[tr])
            else:
                m.fit(X[tr], y[tr])
            fit_s = time.perf_counter() - t
            row = {"variant": name, "draw": draw, "repeat": args.repeat, "fold": k, "n_features": S.p, "n_train": len(tr), "n_test": len(te),
                   **metric_row(y[te], m.predict(X[te]), score_of(m, X[te])), "fit_s": fit_s}
            if kind == "sp":
                g = m.groups_
                row.update(n_stages=len(g), stage_sizes="|".join(str(len(s)) for s in g), composition=S.composition(g),
                           ari_family=adjusted_rand_score(S.family, S.labels(g)), is_main=same(g, S.refs[S.main]),
                           is_3fam=same(g, S.refs["sp_3stage"]) if "sp_3stage" in S.refs else False,
                           partition=" | ".join(";".join(S.feats[c] for c in s) for s in g))
                info = getattr(m, "auto_info_", None)
                if info:
                    row.update(dc_n_sub="|".join(map(str, info.get("n_sub", []))), dc_runaway=info.get("runaway", np.nan),
                               dc_iter=info.get("n_iter"), dc_silhouette=str(info.get("silhouette", "")))
            rows.append({**row, **INFO})
        pd.DataFrame(rows).to_csv(out, index=False)
        print(args.sub, f"k{S.p}", "repeat", args.repeat, "fold", k, "done:", len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
