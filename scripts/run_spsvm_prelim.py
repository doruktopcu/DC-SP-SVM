"""Preliminary SP-SVM on the balanced 10k subsample (mid-report).

Two stages in domain order: conservation, then allele frequency. Same gene-disjoint
folds as scripts/run_baselines_prelim.py (StratifiedGroupKFold, 5 folds, repeats 0-2),
so the numbers sit side by side. Default hyperparameters, no nested CV.
Writes results/spsvm_prelim_folds.csv, results/spsvm_prelim_summary.csv and
figures/spsvm_prelim_map.png (repeat 0, fold 0: test variants after each stage).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from spsvm.feature_groups import GROUPS  # noqa: E402
from run_baselines_prelim import load_features, run_info  # noqa: E402

SRC = ROOT / "data" / "clinvar_base_data_s" / "subsample_10k_seed0.csv.gz"
# Default: the two-stage run. "--three-stage" adds the audited protein predictors as stage 3,
# "--one-stage" uses conservation only, "--residual" uses the residual second coordinate (D4).
# Each variant writes to its own files, so earlier outputs are kept.
THREE = "--three-stage" in sys.argv
ONE = "--one-stage" in sys.argv
SECOND = "residual" if "--residual" in sys.argv else "linear_dir"
TAG = ("spsvm_prelim1" if ONE else "spsvm_prelim3" if THREE else "spsvm_prelim") + ("_resid" if SECOND == "residual" else "")
FOLDS = ROOT / "results" / f"{TAG}_folds.csv"
SUMMARY = ROOT / "results" / f"{TAG}_summary.csv"
FIG = ROOT / "figures" / f"{TAG}_map.png"
STAGES = ["conservation"] if ONE else ["conservation", "allele_frequency"] + (["protein_predictors"] if THREE else [])
FEATURE_SET = "conservation" if ONE else "all_three" if THREE else "conservation+allele_frequency"
REPEATS = [0, 1, 2]
N_SPLITS = 5

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
CLASSES = [(0, "Benign / likely benign", "#2a78d6"), (1, "Pathogenic / likely pathogenic", "#eb6834")]


def plot_map(model, X_te, y_te):
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False})
    zs = model.stage_transform(X_te)
    titles = ["After stage 1: conservation"] + [f"After stage {i + 2}: + {g.replace('_', ' ')}" for i, g in enumerate(STAGES[1:])]
    titles[-1] += " (final map)"
    fig, axes = plt.subplots(1, len(zs), figsize=(6 * len(zs), 5.2), squeeze=False)
    axes = axes[0]
    for ax, z, title in zip(axes, zs, titles):
        for c, name, col in CLASSES:
            m = y_te == c
            ax.scatter(z[m, 0], z[m, 1], s=9, alpha=0.45, color=col, linewidths=0, label=name)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("Coordinate 1: stage SVM score")
        ax.set_ylabel("Coordinate 2: linear SVM direction")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    z = zs[-1]
    pad_x = 0.03 * (z[:, 0].max() - z[:, 0].min())
    pad_y = 0.03 * (z[:, 1].max() - z[:, 1].min())
    x0, x1 = z[:, 0].min() - pad_x, z[:, 0].max() + pad_x
    y0, y1 = z[:, 1].min() - pad_y, z[:, 1].max() + pad_y
    gx, gy = np.meshgrid(np.linspace(x0, x1, 300), np.linspace(y0, y1, 300))
    g = model.final_.decision_function(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    axes[-1].contour(gx, gy, g, levels=[0], colors=INK, linewidths=1.5)
    axes[-1].set_xlim(x0, x1)
    axes[-1].set_ylim(y0, y1)
    axes[-1].text(0.02, 0.02, "Black line: final SVM decision boundary", transform=axes[-1].transAxes, color=INK2, fontsize=10)
    axes[0].legend(frameon=False, loc="upper left", markerscale=2.5, fontsize=10)
    fig.suptitle("SP-SVM on held-out genes (one test fold, n = %d)" % len(y_te), x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG, dpi=200)
    plt.close(fig)


def main():
    df = pd.read_csv(SRC, low_memory=False)
    y = df["y"].astype(int).to_numpy()
    genes = df["base__hugo"].to_numpy()
    X = load_features(df, STAGES)
    sizes = [len(GROUPS[g]) for g in STAGES]
    bounds = np.cumsum([0] + sizes)
    stage_idx = [list(range(bounds[i], bounds[i + 1])) for i in range(len(STAGES))]
    if "--figure-only" in sys.argv:
        tr, te = next(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=0).split(X, y, genes))
        model = SequentialProjectionSVM(stage_idx, cv=5, second_coord=SECOND, random_state=0).fit(X[tr], y[tr], groups=genes[tr])
        plot_map(model, X[te], y[te])
        print("figure only ->", FIG)
        return
    info = run_info()
    rows = []
    for rep in REPEATS:
        folds = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep).split(X, y, genes)
        for k, (tr, te) in enumerate(folds):
            model = SequentialProjectionSVM(stage_idx, cv=5, second_coord=SECOND, random_state=rep).fit(X[tr], y[tr], groups=genes[tr])
            pred = model.predict(X[te])
            s = model.decision_function(X[te])
            z = model.transform(X[te])
            rows.append({"method": "sp_svm_rbf_stages_2d" + ("_residual" if SECOND == "residual" else ""), "feature_set": FEATURE_SET,
                         "split": "gene_disjoint", "repeat": rep, "fold": k, "n_train": len(tr), "n_test": len(te),
                         "genes_shared_train_test": len(set(genes[tr]) & set(genes[te])),
                         "balanced_accuracy": balanced_accuracy_score(y[te], pred),
                         "macro_f1": f1_score(y[te], pred, average="macro"),
                         "mcc": matthews_corrcoef(y[te], pred), "roc_auc": roc_auc_score(y[te], s),
                         "coord_correlation": float(np.corrcoef(z[:, 0], z[:, 1])[0, 1]), **info})
            if rep == 0 and k == 0:
                plot_map(model, X[te], y[te])
            print(f"repeat {rep} fold {k}: bal acc {rows[-1]['balanced_accuracy']:.4f}", flush=True)
    folds_df = pd.DataFrame(rows)
    folds_df.to_csv(FOLDS, index=False)
    metrics = ["balanced_accuracy", "macro_f1", "mcc", "roc_auc", "coord_correlation"]
    summary = folds_df[metrics].agg(["mean", "std"]).T.reset_index().rename(columns={"index": "metric"})
    summary["n_folds"] = len(folds_df)
    for key, v in info.items():
        summary[key] = v
    summary.round(4).to_csv(SUMMARY, index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
