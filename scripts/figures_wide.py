"""Figures of the wide-feature study (Step 15), from results/wide_* (scripts/run_wide.py, scripts/summarise_wide.py).

  figures/final_wide_results.png  balanced accuracy and ROC-AUC of every method with 100, 200 and 300 features without predictor
                                  scores (mean and sd over the 15 gene-disjoint folds); dashed: main SP-SVM on the 29 features with
                                  the protein predictors (same folds)
  figures/final_wide_results_ba.png  the balanced-accuracy row only (slide version)
  figures/final_wide_groups.png   what the automatic groups contain: for 300 features (repeat 0, fold 0), each stage of the
                                  automatic (2 and 5 groups) and hybrid SP-SVM as a bar split by domain family
Palette: report palette (blue, orange, aqua) for method kinds; five categorical slots (validated with the dataviz validator,
light surface: CVD and normal-vision checks pass, contrast WARN -> every bar segment carries a text label) for the families.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figures_final import AQUA, BLUE, GRID, INK, INK2, ORANGE, save  # noqa: E402,F401

RES = ROOT / "results"
SUB = "10k_seed0"
WNAMES = {"lr": "Logistic regression", "linear_svm": "Linear SVM", "rbf_svm": "RBF-SVM", "pca2_logreg": "PCA-2 + logistic",
          "pls2_logreg": "PLS-2 + logistic", "oneshot2_logreg": "One-shot 2D SVM proj. + logistic", "sp_1stage": "SP-SVM, 1 stage",
          "sp_domain": "SP-SVM, 5 domain groups", "sp_auto2": "SP-SVM, 2 automatic groups", "sp_auto5": "SP-SVM, 5 automatic groups",
          "sp_auto_thr": "SP-SVM, automatic (similarity cut)", "sp_hybrid": "SP-SVM, hybrid (C, A fixed + 3 automatic)"}
ORDER = ["sp_hybrid", "sp_auto_thr", "sp_auto5", "sp_auto2", "sp_domain", "sp_1stage", "oneshot2_logreg", "pls2_logreg", "pca2_logreg",
         "rbf_svm", "linear_svm", "lr"]
FAM = {"conservation": ("#2a78d6", "Conservation"), "population": ("#eb6834", "Population frequency"), "substitution": ("#1baf7a", "Substitution"),
       "protein_annotation": ("#eda100", "Protein annotation"), "regulatory_context": ("#e87ba4", "Regulatory / genomic context")}


def kind(v):
    return ORANGE if v.startswith("sp_") else AQUA if v.endswith("_logreg") else BLUE


def fig_results(rows=("balanced_accuracy", "roc_auc"), name="final_wide_results.png"):
    s = pd.read_csv(RES / f"wide_{SUB}_summary.csv")
    ref = s[s.variant == "sp_main_29pred"].iloc[0]
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.2, 2.8 * len(rows) if len(rows) > 1 else 3.6), sharey=True,
                             gridspec_kw={"wspace": 0.07, "hspace": 0.32}, squeeze=False)
    if len(rows) == 1:
        fig.subplots_adjust(top=0.84, bottom=0.2)
    y = np.arange(len(ORDER))
    spec = {"balanced_accuracy": (100, "Balanced accuracy (%)"), "roc_auc": (1, "ROC-AUC")}
    for col, k in enumerate((100, 200, 300)):
        t = s[s.k == k].set_index("variant")
        for row, m in enumerate(rows):
            mult, lab = spec[m]
            ax = axes[row, col]
            for yi, v in zip(y, ORDER):
                if v in t.index:
                    ax.errorbar(t.loc[v, f"{m}_mean"] * mult, yi, xerr=t.loc[v, f"{m}_std"] * mult, fmt="o", ms=4, color=kind(v), elinewidth=1.1, capsize=0)
            ax.axvline(ref[f"{m}_mean"] * mult, color=INK2, lw=0.8, ls="--")
            ax.set_xlabel(lab)
            ax.grid(axis="y", visible=False)
            if row == 0:
                ax.set_title(f"{k} features", fontsize=8.5, color=INK)
    lo_b = min(s[s.k.isin([100, 200, 300]) & s.variant.isin(ORDER)].balanced_accuracy_mean * 100) - 1.2
    hi_b = ref.balanced_accuracy_mean * 100 + 0.8
    lo_a = min(s[s.k.isin([100, 200, 300]) & s.variant.isin(ORDER)].roc_auc_mean) - 0.006
    for col in range(3):
        for row, m in enumerate(rows):
            axes[row, col].set_xlim(*((lo_b, hi_b) if m == "balanced_accuracy" else (lo_a, ref.roc_auc_mean + 0.004)))
    for row in range(len(rows)):
        axes[row, 0].set_yticks(y)
        axes[row, 0].set_yticklabels([WNAMES[v] for v in ORDER])
    h = [Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in ((ORANGE, "SP-SVM (2D map)"), (BLUE, "all features"), (AQUA, "2D projection + logistic"))]
    h.append(Line2D([], [], color=INK2, ls="--", lw=0.8, label="main SP-SVM, 29 features with predictors"))
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.55, 1.0), fontsize=7)
    fig.text(0.99, 0.0, "no predictor scores among the 100-300 features; mean ± sd over 15 gene-disjoint folds of the main subsample",
             ha="right", fontsize=6.5, color=INK2)
    save(fig, name)


def fig_groups(k=300, rep=0, fold=0):
    gr = pd.read_csv(RES / f"wide_{SUB}_k{k}_r{rep}_groups.csv")
    gr = gr[gr.fold == fold]
    gs = pd.read_csv(RES / f"wide_{SUB}_groups_summary.csv").set_index(["k", "variant"])
    panels = [v for v in ("sp_auto2", "sp_auto5", "sp_hybrid") if v in set(gr.variant)]
    nst = [gr[gr.variant == v].stage.nunique() for v in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(6.8, 0.42 * sum(nst) + 0.55 * len(panels) + 0.5),
                             gridspec_kw={"height_ratios": nst, "hspace": 0.75})
    axes = np.atleast_1d(axes)
    for ax, v in zip(axes, panels):
        h = gr[gr.variant == v]
        stages = sorted(h.stage.unique())
        for i, st in enumerate(stages):
            c = h[h.stage == st].domain.value_counts()
            left = 0
            for fam in FAM:
                n = int(c.get(fam, 0))
                if n == 0:
                    continue
                ax.barh(-i, n, left=left, color=FAM[fam][0], edgecolor="#fcfcfb", linewidth=1.0, height=0.7)
                if n >= 6:
                    ax.text(left + n / 2, -i, str(n), ha="center", va="center", fontsize=6.5, color=INK)
                left += n
            fixed = not h[h.stage == st].auto.iloc[0]
            ax.text(left + 3, -i, f"{left}" + (" (fixed)" if fixed else ""), va="center", fontsize=6.5, color=INK2)
        ax.set_yticks([-i for i in range(len(stages))])
        ax.set_yticklabels([f"stage {i + 1}" for i in range(len(stages))])
        ax.set_xlim(0, 175 if v != "sp_auto2" else 190)
        ax.grid(axis="y", visible=False)
        r = gs.loc[(k, v)]
        scope = " (clustered columns)" if v == "sp_hybrid" else ""
        ax.set_title(f"{WNAMES[v]}: ARI with the domain families{scope} {r.ari_domain_mean:.2f}, stability across folds (ARI) {r.stability_ari_mean:.2f}",
                     fontsize=7.5, color=INK, loc="left")
    axes[-1].set_xlabel("number of features in the stage")
    h = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in FAM.values()]
    fig.subplots_adjust(top=0.92)
    fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=6.8)
    fig.text(0.99, -0.01, f"{k} features, repeat {rep}, fold {fold}; groups found on the training fold; stage order by strength",
             ha="right", fontsize=6.5, color=INK2)
    save(fig, "final_wide_groups.png")


if __name__ == "__main__":
    fig_results()
    fig_results(rows=("balanced_accuracy",), name="final_wide_results_ba.png")  # slide version
    fig_groups()
