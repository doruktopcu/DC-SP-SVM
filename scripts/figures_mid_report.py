"""Slide figures for the mid-report (results chart is a dot plot: the axis does not start at zero).

Writes:
  figures/method_diagram.png       SP-SVM pipeline, three stages
  figures/stage_progression.png    balanced accuracy as feature groups are added (SP-SVM vs full-feature SVMs)
  figures/results_dotplot.png         every method on all three groups, SP-SVM highlighted
Reads results/baseline_prelim_summary.csv, results/spsvm_prelim{1,,3}_summary.csv and
results/results_table_prelim.csv. No numbers are typed in by hand.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
STAGE_FILL, GROUP_FILL = "#e9f1fb", "#f1f0ec"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
})


def box(ax, x, y, w, h, text, fill, edge, size=13, weight="normal", color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=fill, edgecolor=edge, linewidth=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, weight=weight, color=color)


def arrow(ax, x0, y0, x1, y1, label=None, dy=0.18):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18, color=INK2, linewidth=1.6))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center", va="bottom", fontsize=12, color=INK2)


def method_diagram():
    fig, ax = plt.subplots(figsize=(14, 4.9))
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 4.9)
    ax.axis("off")
    w, gap, gy, sy, h = 2.7, 1.3, 0.3, 2.3, 1.35
    xs = [0.3 + i * (w + gap) for i in range(3)]
    groups = ["Conservation\n9 scores", "Allele frequency\n12 frequencies", "Protein predictors\n8 audited scores"]
    stages = ["Stage 1\nSVM on\nconservation", "Stage 2\nSVM on\nz1 + group 2", "Stage 3\nSVM on\nz2 + group 3"]
    for i, (x, gtext, stext) in enumerate(zip(xs, groups, stages)):
        box(ax, x, gy, w, h, gtext, GROUP_FILL, "#b9b7b0")
        box(ax, x, sy, w, h, stext, STAGE_FILL, BLUE)
        arrow(ax, x + w / 2, gy + h, x + w / 2, sy)
        nxt = xs[i + 1] if i < 2 else xs[2] + w + gap
        arrow(ax, x + w, sy + h / 2, nxt, sy + h / 2, label=f"z{i + 1}\n(2D)", dy=0.12)
    box(ax, xs[2] + w + gap, sy, 2.6, h, "Final SVM\non z3\n→ P / B", "#14213d", "#14213d", color=SURFACE, weight="bold")
    ax.text(0.3, 4.5, "Each stage outputs a 2D point: its SVM score (coordinate 1) and a second linear SVM direction (coordinate 2).",
            fontsize=12.5, color=INK2)
    ax.text(0.3, 4.1, "Scores passed to the next stage are out-of-fold (cross-fitted), so no stage sees its own training fit.",
            fontsize=12.5, color=INK2)
    fig.savefig(FIG / "method_diagram.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def stage_progression():
    base = pd.read_csv(RES / "baseline_prelim_summary.csv")
    base = base[base.split == "gene_disjoint"]
    sets = ["conservation", "conservation+allele_frequency", "all_three"]
    sp = [pd.read_csv(RES / f).set_index("metric") for f in ["spsvm_prelim1_summary.csv", "spsvm_prelim_summary.csv", "spsvm_prelim3_summary.csv"]]
    series = [
        ("RBF SVM, all features", BLUE, [base[(base.feature_set == s) & (base.method == "rbf_svm")].iloc[0] for s in sets]),
        ("Linear SVM, all features", AQUA, [base[(base.feature_set == s) & (base.method == "linear_svm")].iloc[0] for s in sets]),
    ]
    x = [1, 2, 3]
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, col, rows in series:
        m = [100 * r.balanced_accuracy_mean for r in rows]
        sd = [100 * r.balanced_accuracy_std for r in rows]
        ax.errorbar(x, m, yerr=sd, color=col, linewidth=2, marker="o", markersize=8, capsize=4, label=name)
    m = [100 * s.loc["balanced_accuracy", "mean"] for s in sp]
    sd = [100 * s.loc["balanced_accuracy", "std"] for s in sp]
    ax.errorbar(x, m, yerr=sd, color=ORANGE, linewidth=2.5, marker="s", markersize=9, capsize=4, label="SP-SVM, 2D map")
    for xi, mi in zip(x, m):
        ax.text(xi + 0.06, mi - 1.1, f"{mi:.1f}", color=INK, fontsize=12)
    ax.set_xticks(x, ["Conservation", "+ Allele frequency", "+ Protein predictors"])
    ax.set_xlim(0.7, 3.4)
    ax.set_ylabel("Balanced accuracy (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Each feature group adds accuracy; the 2D map keeps up", loc="left", color=INK)
    fig.text(0.01, 0.01, "Gene-disjoint 5-fold CV x 3 repeats, mean ± sd. Preliminary: default hyperparameters.", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "stage_progression.png", dpi=200)
    plt.close(fig)


def results_dotplot():
    t = pd.read_csv(RES / "results_table_prelim.csv").sort_values("balanced_accuracy_mean")
    fig, ax = plt.subplots(figsize=(10, 6.2))
    colors = [ORANGE if m.startswith("sp_svm") else (BLUE if d in ("1", "2", "3") else "#9a9890") for m, d in zip(t.method, t.dimension.astype(str))]
    y = list(range(len(t)))
    for yi, v, sd, c in zip(y, t.balanced_accuracy_mean, t.balanced_accuracy_std, colors):
        ax.errorbar(100 * v, yi, xerr=100 * sd, fmt="o", color=c, markersize=11, ecolor=c, elinewidth=2, capsize=4)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    labels = [f"{l}  [{d}D]" if str(d) in ("1", "2", "3") else f"{l}  [all]" for l, d in zip(t.label, t.dimension.astype(str))]
    ax.set_yticks(list(y), labels)
    for yi, v, sd in zip(y, t.balanced_accuracy_mean, t.balanced_accuracy_std):
        ax.text(100 * (v + sd) + 0.15, yi, f"{100 * v:.1f}", va="center", fontsize=11, color=INK)
    lo = 100 * t.balanced_accuracy_mean.min() - 1.5
    ax.set_xlim(lo, 96.5)
    ax.set_xlabel("Balanced accuracy (%)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=10, color=c) for c in (ORANGE, BLUE, "#9a9890")]
    ax.legend(handles, ["SP-SVM (2D)", "Other low-dimensional methods", "Full-feature methods"], frameon=False,
              loc="upper center", bbox_to_anchor=(0.35, -0.12), ncol=3, fontsize=11)
    ax.set_title("All methods, same 15 gene-disjoint folds", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "results_dotplot.png", dpi=200)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    method_diagram()
    stage_progression()
    results_dotplot()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
