"""Interpretability of the 4-stage SP-SVM (conservation | allele frequency | protein predictors | substitution) on the clean 10k subsample,
first gene-disjoint fold of repeat 0 (training 8,000-ish variants, test ~2,000, test genes unseen). Outputs results/interp_*.csv and figures/interp_*.png.
 1. per-stage evidence: AUC / balanced accuracy of the stage score f_t on the test fold, correlation of the two map coordinates
 2. trajectories: stage-wise probability p_t from a one-dimensional logistic on f_t (fitted on the OUT-OF-FOLD training scores)
 3. flips: how many test variants change predicted class from one stage to the next, and whether the change is right or wrong
 4. group permutation importance on the final model (test fold, 20 shuffles), and the final 2D map"""
import sys, warnings
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
import run_standard as R  # noqa: E402

df, X, y, genes = R.load("10k_seed0")
tr, te = next(iter(R.StratifiedGroupKFold(R.N_SPLITS, shuffle=True, random_state=0).split(X, y, genes)))
assert not set(genes[tr]) & set(genes[te])
names = ["conservation", "allele frequency", "protein predictors", "substitution"]
parts = R.PARTS["4_stages_C_A_P_S"]
m = SequentialProjectionSVM(parts, final="logreg", random_state=0, keep_stage_z=True).fit(X[tr], y[tr], groups=genes[tr])
Zte = m.stage_transform(X[te])
rows, P, pred = [], [], []
for t, (nm, Ztr, Zt) in enumerate(zip(names, m.stage_z_train_, Zte)):
    lr = LogisticRegression().fit(Ztr[:, [0]], y[tr])       # 1-D calibration of the stage score on out-of-fold training scores
    p = lr.predict_proba(Zt[:, [0]])[:, 1]; P.append(p); pred.append((p > 0.5).astype(int))
    rows.append({"stage": t + 1, "group": nm, "test_auc_f": roc_auc_score(y[te], Zt[:, 0]), "test_ba_f": balanced_accuracy_score(y[te], pred[-1]),
                 "corr_coord1_coord2": float(np.corrcoef(Zt[:, 0], Zt[:, 1])[0, 1]), "mean_p_pathogenic": float(p[y[te] == 1].mean()), "mean_p_benign": float(p[y[te] == 0].mean())})
fin = m.predict(X[te]); rows.append({"stage": "final", "group": "logistic on z_T", "test_auc_f": roc_auc_score(y[te], m.decision_function(X[te])), "test_ba_f": balanced_accuracy_score(y[te], fin)})
pd.DataFrame(rows).to_csv(ROOT / "results" / "interp_stage_evidence.csv", index=False); print(pd.DataFrame(rows).round(4).to_string(index=False))
fl = []
for t in range(1, len(P)):
    ch = pred[t] != pred[t - 1]; right_after = pred[t] == y[te]
    fl.append({"from": names[t - 1], "to": names[t], "changed": int(ch.sum()), "wrong_to_right": int((ch & right_after).sum()), "right_to_wrong": int((ch & ~right_after).sum())})
pd.DataFrame(fl).to_csv(ROOT / "results" / "interp_flips.csv", index=False); print(pd.DataFrame(fl).to_string(index=False))
rng = np.random.default_rng(0); base = balanced_accuracy_score(y[te], m.predict(X[te])); imp = []
for nm, cols in zip(names, parts):
    d = []
    for _ in range(20):
        Xp = X[te].copy(); Xp[:, cols] = Xp[rng.permutation(len(te))][:, cols]
        d.append(base - balanced_accuracy_score(y[te], m.predict(Xp)))
    imp.append({"group": nm, "ba_drop_mean": float(np.mean(d)), "ba_drop_sd": float(np.std(d))})
pd.DataFrame(imp).to_csv(ROOT / "results" / "interp_group_permutation.csv", index=False); print(pd.DataFrame(imp).round(4).to_string(index=False))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
Z = Zte[-1]
for c, col, lab in ((0, "#1f77b4", "benign"), (1, "#d62728", "pathogenic")):
    ax[0].scatter(Z[y[te] == c, 0], Z[y[te] == c, 1], s=5, alpha=.45, c=col, label=lab)
ax[0].set(xlabel="coordinate 1 (stage score $f_4$)", ylabel="coordinate 2", title="Final 2D map, test fold (unseen genes)"); ax[0].legend(markerscale=3)
ids = np.concatenate([rng.choice(np.flatnonzero(y[te] == c), 4, replace=False) for c in (0, 1)])
for i in ids:
    ax[1].plot(range(1, 5), [P[t][i] for t in range(4)], "-o", c="#d62728" if y[te][i] else "#1f77b4", alpha=.8)
ax[1].set(xticks=range(1, 5), xticklabels=["C", "+A", "+P", "+S"], ylabel="P(pathogenic) from stage score", title="Trajectories of 8 test variants (red: pathogenic)", ylim=(0, 1))
ax[2].bar(names, [r["ba_drop_mean"] for r in imp], yerr=[r["ba_drop_sd"] for r in imp], color="#555"); ax[2].set(ylabel="drop in balanced accuracy", title="Permutation importance of each group"); ax[2].tick_params(axis="x", rotation=20)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "interp_overview.png", dpi=170)
