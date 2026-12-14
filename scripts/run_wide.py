"""Many features without predictor scores, and automatic groups (Step 15). python scripts/run_wide.py <k> <repeat> [subsample]

Features: data/clinvar_base_data_s/wide_v1.csv.gz (scripts/build_wide_features.py): 322 measured or curated annotations and
properties of the substitution, none of them the output of another predictor. k in {100, 200, 300}: the first k features of the
fixed priority order (results/wide_feature_catalogue.csv; nested sets, no label used to choose them).
Data and folds: the main subsample clean_<subsample> (default 10k_seed0), its rows in the same order, gene-disjoint
StratifiedGroupKFold, 5 folds, random_state = repeat: the same folds as scripts/run_final.py, so every result here can be
compared fold by fold with the final benchmark (29 features with the protein predictors).
Missing values: one indicator per population source is already a feature; the rest is median-imputed inside the training fold
(no per-column indicators, add_indicator=False everywhere). No tuning: C = 1, gamma = "scale" (inside SP-SVM as well).

Methods (all with the same preprocessing):
  lr, linear_svm, rbf_svm                         all k features
  pca2_logreg, pls2_logreg, oneshot2_logreg       2D projections of all k features with a logistic final classifier
  sp_1stage                                       SP-SVM, one stage of all k features
  sp_domain                                       SP-SVM, five domain groups in the order conservation, population frequency,
                                                  substitution, protein annotation, regulatory/genomic context
  sp_auto2, sp_auto5                              SP-SVM, groups found automatically inside the training fold (2 or 5 clusters,
                                                  spsvm.auto_groups, stage order by strength)
  sp_auto_thr                                     automatic groups cut at similarity 0.5, clusters below 5 columns merged
  sp_hybrid                                       conservation and population frequency as fixed stages, the other families
                                                  (substitution, protein annotation, context) clustered automatically (3 groups)
Every SP-SVM: RBF stages, cross-fitting over 5 gene-grouped folds, linear-SVM second coordinate, d = 2, logistic final (as MAIN).
Writes results/wide_<subsample>_k<k>_r<repeat>.csv (metrics per method and fold) and results/wide_<subsample>_k<k>_r<repeat>_groups.csv
(the stage groups each automatic or hybrid SP-SVM used, per fold: one row per feature).
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression  # noqa: F401  (PLSProjection uses it)
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.baselines import OneShotSVMProjection, PLSProjection  # noqa: E402
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from run_baselines_prelim import run_info  # noqa: E402
from run_remaining import metric_row, score_of  # noqa: E402

D, RES, INFO = ROOT / "data" / "clinvar_base_data_s", ROOT / "results", run_info()
DOMAIN = ["conservation", "population", "substitution", "protein_annotation", "regulatory_context"]
N_SPLITS = 5


PRED = ["sift__score", "provean__score", "mutation_assessor__score", "lrt__lrt_score", "eve__score", "esm1b__score",
        "primateai__primateai_score", "alphamissense__am_pathogenicity"]  # the 8 audited protein predictors (tier A)


def load(k, sub="10k_seed0", with_pred=False):
    """First k wide features (+ the 8 protein predictors of the final benchmark as a sixth family if with_pred)."""
    cat = pd.read_csv(RES / "wide_feature_catalogue.csv")
    cat = cat[cat.kept & (cat.priority <= k)].sort_values("priority")
    feats = cat.feature.tolist()
    base = pd.read_csv(D / f"clean_{sub}.csv.gz", usecols=["base__uid", "base__original_line", "base__hugo", "label"] + (PRED if with_pred else []))
    wide = pd.read_csv(D / "wide_v1.csv.gz", usecols=["base__original_line", "base__uid"] + feats)
    df = base.merge(wide, on="base__original_line", how="left", validate="1:1", suffixes=("", "_w"))
    assert (df.base__uid == df.base__uid_w).all() and len(df) == len(base)  # same rows, same order as the clean subsample
    fam = cat.set_index("feature").group.reindex(feats).to_numpy()
    if with_pred:
        feats = feats + PRED
        fam = np.concatenate([fam, ["protein_predictors"] * len(PRED)])
    X = df[feats].to_numpy(float)
    return X, df.label.to_numpy(int), df.base__hugo.to_numpy(), feats, fam


def prep():
    return [SimpleImputer(strategy="median"), StandardScaler()]


def methods(fam):
    dom = [list(np.flatnonzero(fam == g)) for g in DOMAIN + ["protein_predictors"] if (fam == g).any()]
    fixed = [list(np.flatnonzero(fam == g)) for g in ("conservation", "population")]
    rest = [i for i in range(len(fam)) if fam[i] not in ("conservation", "population")]
    sp = dict(final="logreg", add_indicator=False)
    return {
        "lr": ("base", lambda rep: make_pipeline(*prep(), LogisticRegression(max_iter=5000))),
        "linear_svm": ("base", lambda rep: make_pipeline(*prep(), LinearSVC(C=1.0, dual=False, max_iter=10000))),
        "rbf_svm": ("base", lambda rep: make_pipeline(*prep(), SVC(kernel="rbf", C=1.0, gamma="scale"))),
        "pca2_logreg": ("base", lambda rep: make_pipeline(*prep(), PCA(2), StandardScaler(), LogisticRegression(max_iter=2000))),
        "pls2_logreg": ("base", lambda rep: make_pipeline(*prep(), PLSProjection(2), StandardScaler(), LogisticRegression(max_iter=2000))),
        "oneshot2_logreg": ("base", lambda rep: make_pipeline(*prep(), OneShotSVMProjection(2), StandardScaler(), LogisticRegression(max_iter=2000))),
        "sp_1stage": ("sp", lambda rep: SequentialProjectionSVM([list(range(len(fam)))], random_state=rep, **sp)),
        "sp_domain": ("sp", lambda rep: SequentialProjectionSVM(dom, random_state=rep, **sp)),
        "sp_auto2": ("sp", lambda rep: SequentialProjectionSVM([], auto_group={"n_groups": 2, "min_size": 5}, random_state=rep, **sp)),
        "sp_auto5": ("sp", lambda rep: SequentialProjectionSVM([], auto_group={"n_groups": 5, "min_size": 5}, random_state=rep, **sp)),
        "sp_auto3": ("sp", lambda rep: SequentialProjectionSVM([], auto_group={"n_groups": 3, "min_size": 5}, random_state=rep, **sp)),
        "sp_auto8": ("sp", lambda rep: SequentialProjectionSVM([], auto_group={"n_groups": 8, "min_size": 5}, random_state=rep, **sp)),
        "sp_auto_thr": ("sp", lambda rep: SequentialProjectionSVM([], auto_group={"threshold": 0.5, "min_size": 5}, random_state=rep, **sp)),
        "sp_hybrid": ("sp", lambda rep: SequentialProjectionSVM(fixed, auto_group={"columns": rest, "n_groups": 3, "min_size": 5},
                                                                random_state=rep, **sp)),
    }


def main():
    """run_wide.py <k>[p] <repeat> [subsample] [method,method,...] [tag]; a trailing "p" on k adds the 8 protein predictors."""
    kk, rep = sys.argv[1], int(sys.argv[2])
    with_pred = kk.endswith("p")
    k = int(kk.rstrip("p"))
    sub = sys.argv[3] if len(sys.argv) > 3 else "10k_seed0"
    only = sys.argv[4].split(",") if len(sys.argv) > 4 else None
    X, y, genes, feats, fam = load(k, sub, with_pred)
    M = methods(fam)
    M.pop("sp_auto3"); M.pop("sp_auto8")  # only in the sweep (named explicitly)
    if only:
        M = {n: methods(fam)[n] for n in only}
    tag = f"wide_{sub}_k{kk}_r{rep}" + (f"_{sys.argv[5]}" if len(sys.argv) > 5 else ("_" + "_".join(only) if only else ""))
    rows, grows = [], []
    for fold, (tr, te) in enumerate(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes)):
        for name, (kind, make) in M.items():
            m = make(rep)
            t = time.perf_counter()
            m.fit(X[tr], y[tr], groups=genes[tr]) if kind == "sp" else m.fit(X[tr], y[tr])
            fit_s = time.perf_counter() - t
            row = {"variant": name + ("+pred" if with_pred else ""), "k": k, "n_features": X.shape[1], "repeat": rep, "fold": fold, "n_train": len(tr), "n_test": len(te),
                   **metric_row(y[te], m.predict(X[te]), score_of(m, X[te])), "fit_s": fit_s}
            if kind == "sp":
                z = m.transform(X[te])
                row["coord_correlation"] = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
                row["n_stages"] = len(m.groups_)
                row["stage_sizes"] = "|".join(str(len(g)) for g in m.groups_)
                if m.auto_group is not None:
                    for s, g in enumerate(m.groups_):
                        for c in g:
                            grows.append({"variant": name + ("+pred" if with_pred else ""), "k": k, "repeat": rep, "fold": fold, "stage": s, "feature": feats[c], "domain": fam[c],
                                          "auto": g in m.auto_groups_})
            rows.append({**row, **INFO})
            print(sub, "k", k, "repeat", rep, "fold", fold, name, f"{row['balanced_accuracy']:.4f}", f"{fit_s:.1f}s", flush=True)
        pd.DataFrame(rows).to_csv(RES / f"{tag}.csv", index=False)
        if grows:
            pd.DataFrame(grows).to_csv(RES / f"{tag}_groups.csv", index=False)


if __name__ == "__main__":
    main()
