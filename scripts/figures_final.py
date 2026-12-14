"""Figures of the final report, from results/final_* (scripts/run_final.py, scripts/summarise_final.py).

  figures/final_main_results.png   balanced accuracy and ROC-AUC of every method (clean 10k, 15 gene-disjoint folds)
  figures/final_ablations.png      design choices D1-D6: difference to the reference, per fold mean and range, Holm-significant filled
  figures/final_accuracy_vs_d.png  balanced accuracy and ROC-AUC against the map dimension d (two- and three-stage designs)
  figures/final_robustness.png     main comparison on the main draw, three disjoint draws and the 30k subsample
  figures/final_reliability.png    reliability curves of the probability outputs (pooled test predictions)
  figures/final_map.png            the 2D map of held-out variants after stage 1 and stage 2 (repeat 0, fold 0), and stage scores
Colours: reference palette of the report figures (blue, orange, aqua; benign blue, pathogenic orange). Python 3.12.1.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
RES, FIG = ROOT / "results", ROOT / "figures"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d9d8d3"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9890"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5})

NAMES = {
    "sp_main": "SP-SVM, 2 stages C | A+P (main)", "sp_3stage": "SP-SVM, 3 stages C, A, P", "sp_main_rbf_final": "SP-SVM main, RBF final",
    "d6_1stage": "SP-SVM, 1 stage (all 29)", "nested_partition_choice": "SP-SVM, partition by nested CV",
    "logistic_regression": "Logistic regression", "linear_svm": "Linear SVM", "rbf_svm": "RBF-SVM", "gaussian_nb": "Gaussian naive Bayes",
    "pca2_rbf": "PCA-2 + RBF-SVM", "pca3_rbf": "PCA-3 + RBF-SVM", "pls2_rbf": "PLS-2 + RBF-SVM", "pls3_rbf": "PLS-3 + RBF-SVM",
    "lda1_rbf": "LDA-1 + RBF-SVM", "oneshot2_rbf": "One-shot 2D SVM proj. + RBF", "oneshot3_rbf": "One-shot 3D SVM proj. + RBF",
    "svm_rfe_2": "SVM-RFE, 2 features", "svm_rfe_3": "SVM-RFE, 3 features", "svm_rfe_10": "SVM-RFE, 10 features",
    "rbf_svm_tuned": "RBF-SVM, nested C and gamma", "logistic_regression_tuned": "Logistic regression, nested C",
    "linear_svm_tuned": "Linear SVM, nested C", "sp_main_tuned_C_gamma": "SP-SVM main, nested stage C and gamma",
    "oneshot2_logreg": "One-shot 2D SVM proj. + logistic", "oneshot3_logreg": "One-shot 3D SVM proj. + logistic", "pls2_logreg": "PLS-2 + logistic",
    "pca2_logreg": "PCA-2 + logistic", "lda1_logreg": "LDA-1 + logistic",
}
ABL = [  # (section, variant, label)
    ("D1 stage kernel", "d1_main_linear_stages", "linear stages (2 stages)"), ("D1 stage kernel", "d1_3stage_linear_stages", "linear stages (3 stages)"),
    ("D2 cross-fitting", "d2_main_no_crossfit", "off (2 stages)"), ("D2 cross-fitting", "d2_3stage_no_crossfit", "off (3 stages)"),
    ("D3 group order", "d3_main_reversed_AP_C", "A+P | C (2 stages reversed)"), ("D3 group order", "d3_order_random", "random order (3 stages)"),
    ("D3 group order", "d3_order_greedy", "greedy order, inner CV (3 stages)"), ("D3 group order", "d3_order_PAC", "P, A, C (3 stages)"),
    ("D4 second coordinate", "d4_main_residual", "residual direction"), ("D4 second coordinate", "d4_main_orth", "orthogonal direction"),
    ("D5 missing values", "d5_main_no_indicator", "no indicators (2 stages)"), ("D5 missing values", "d5_main_skip_group", "skip missing group (2 stages)"),
    ("D5 missing values", "d5_3stage_no_indicator", "no indicators (3 stages)"), ("D5 missing values", "d5_3stage_skip_group", "skip missing group (3 stages)"),
    ("D6 dimension, stages", "d6_main_d3", "d = 3"), ("D6 dimension, stages", "d6_main_d4", "d = 4"),
    ("D6 dimension, stages", "d6_1stage", "1 stage (all 29)"), ("D6 dimension, stages", "d6_2stage_CA_P", "2 stages C+A | P"),
    ("D6 dimension, stages", "sp_3stage", "3 stages C, A, P"), ("D6 dimension, stages", "d6_6stage_halves", "6 stages (halves)"),
    ("Final classifier", "sp_main_rbf_final", "RBF-SVM instead of logistic"),
]


def save(fig, name):
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", name)


def summary(sub="10k_seed0"):
    return pd.read_csv(RES / f"final_{sub}_summary.csv")


def folds(sub="10k_seed0"):
    return pd.read_csv(RES / f"final_{sub}_folds.csv", low_memory=False)


def fig_main():
    s = summary()
    s = s[s["mode"].isin(["core", "std", "tuned", "extra"])]
    keep = ["sp_main", "nested_partition_choice", "sp_3stage", "d6_1stage", "logistic_regression", "linear_svm", "rbf_svm", "rbf_svm_tuned", "gaussian_nb",
            "oneshot2_logreg", "pls2_logreg", "lda1_logreg", "oneshot2_rbf", "oneshot3_rbf", "pls2_rbf", "pls3_rbf", "lda1_rbf", "pca2_rbf", "pca3_rbf", "svm_rfe_10", "svm_rfe_3", "svm_rfe_2"]
    s = s[s.variant.isin(keep)].drop_duplicates("variant").set_index("variant").loc[[k for k in keep if k in set(s.variant)]]
    kind = {v: (ORANGE if v.startswith(("sp_", "nested", "d6_")) else BLUE if v in ("logistic_regression", "linear_svm", "rbf_svm", "rbf_svm_tuned", "gaussian_nb") else AQUA) for v in s.index}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.6), sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(s))[::-1]
    for ax, m, lab in ((axes[0], "balanced_accuracy", "Balanced accuracy (%)"), (axes[1], "roc_auc", "ROC-AUC")):
        k = 100 if m == "balanced_accuracy" else 1
        for yi, (v, r) in zip(y, s.iterrows()):
            ax.errorbar(r[f"{m}_mean"] * k, yi, xerr=r[f"{m}_std"] * k, fmt="o", ms=5, color=kind[v], ecolor=kind[v], elinewidth=1.2, capsize=0)
        ref = s.loc["sp_main", f"{m}_mean"] * k
        ax.axvline(ref, color=ORANGE, lw=0.8, ls="--")
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y); axes[0].set_yticklabels([NAMES.get(v, v) for v in s.index])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in ((ORANGE, "SP-SVM (2D map)"), (BLUE, "all 29 features"), (AQUA, "projection or selection to 1-10 dims"))]
    fig.subplots_adjust(top=0.93)
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 0.995))
    fig.text(0.99, 0.0, "mean ± sd over 15 gene-disjoint folds of the main subsample; dashed line: main SP-SVM", ha="right", fontsize=6.5, color=INK2)
    save(fig, "final_main_results.png")


def fig_ablations():
    f, s = folds(), summary()
    rows = []
    for sec, v, lab in ABL:
        r = s[(s.variant == v) & s["mode"].isin(["core", "order"])]
        if r.empty or pd.isna(r.iloc[0].get("reference")):
            continue
        r = r.iloc[0]
        a = f[(f["mode"] == r["mode"]) & (f.variant == v)].set_index(["repeat", "fold"]).sort_index().balanced_accuracy
        b = f[(f["mode"] == "core") & (f.variant == r.reference)].set_index(["repeat", "fold"]).sort_index().balanced_accuracy
        d = 100 * (a - b)
        rows.append((sec, lab, d.mean(), d.quantile(0.1), d.quantile(0.9), r.p_holm_balanced_accuracy < 0.05, "2 stages" if r.reference == "sp_main" else "3 stages"))
    fig, ax = plt.subplots(figsize=(6.4, 0.2 * len(rows) + 0.25 * 7 + 0.6))
    ypos, yl, y, last = [], [], 0, None
    for sec, lab, m, lo, hi, sig, ref in rows:
        if sec != last:
            y -= 1.1
            ax.text(-0.02, y, sec, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, weight="bold", color=INK)
            last = sec
        y -= 0.85
        col = BLUE if ref == "2 stages" else AQUA
        ax.plot([lo, hi], [y, y], color=col, lw=1.4, solid_capstyle="round")
        ax.plot(m, y, "o", ms=5.5, color=col, mfc=col if sig else SURFACE, mew=1.4)
        ypos.append(y); yl.append(lab)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(ypos); ax.set_yticklabels(yl, fontsize=7)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in balanced accuracy to the reference (percentage points)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=BLUE, label="reference: 2 stages C | A+P"), Line2D([], [], marker="o", ls="", color=AQUA, label="reference: 3 stages C, A, P"),
         Line2D([], [], marker="o", ls="", color=INK2, mfc=SURFACE, label="open: n.s. after Holm")]
    ax.legend(handles=h, loc="upper left", fontsize=6.5, frameon=False)
    ax.text(1.0, -0.06 - 0.6 / max(len(rows), 1), "dot: mean of 15 paired fold differences; line: 10th to 90th percentile of the fold differences", transform=ax.transAxes, ha="right", va="top", fontsize=6.3, color=INK2)
    save(fig, "final_ablations.png")


def fig_d():
    s = summary()
    s = s[s["mode"] == "core"].set_index("variant")
    lines = {"2 stages C | A+P": ["sp_main", "d6_main_d3", "d6_main_d4"], "3 stages C, A, P": ["sp_3stage", "d6_3stage_d3"]}
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.4), gridspec_kw={"wspace": 0.35})
    for ax, m, lab, k in ((axes[0], "balanced_accuracy", "Balanced accuracy (%)", 100), (axes[1], "roc_auc", "ROC-AUC", 1)):
        for (name, vs), col in zip(lines.items(), (BLUE, AQUA)):
            vs = [v for v in vs if v in s.index]
            d = np.arange(2, 2 + len(vs))
            mu, sd = s.loc[vs, f"{m}_mean"] * k, s.loc[vs, f"{m}_std"] * k
            ax.plot(d, mu, "-o", color=col, lw=2, ms=6, label=name)
            ax.fill_between(d, mu - sd, mu + sd, color=col, alpha=0.12, lw=0)
        ax.set_xticks([2, 3, 4]); ax.set_xlabel("map dimension d"); ax.set_ylabel(lab)
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.text(0.99, -0.12, "mean over 15 folds; band ± 1 sd", ha="right", fontsize=6.3, color=INK2)
    save(fig, "final_accuracy_vs_d.png")


def fig_robust():
    subs = [("10k_seed0", "main 10k"), ("10k_seed21_disjoint", "disjoint 10k #1"), ("10k_seed22_disjoint", "disjoint 10k #2"),
            ("10k_seed23_disjoint", "disjoint 10k #3"), ("30k_seed0", "30k")]
    methods = [("logistic_regression", "Logistic regression", BLUE, "s"), ("rbf_svm", "RBF-SVM", BLUE, "D"), ("sp_main", "SP-SVM, 2 stages", ORANGE, "o"),
               ("sp_3stage", "SP-SVM, 3 stages", ORANGE, "^"), ("d6_1stage", "SP-SVM, 1 stage", ORANGE, "v")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"wspace": 0.3})
    for ax, m, lab, k in ((axes[0], "balanced_accuracy", "Balanced accuracy (%)", 100), (axes[1], "roc_auc", "ROC-AUC", 1)):
        for j, (sub, _) in enumerate(subs):
            p = RES / f"final_{sub}_summary.csv"
            if not p.exists():
                continue
            s = pd.read_csv(p)
            s = s[s["mode"] == ("core" if sub == "10k_seed0" else "robust")].set_index("variant")
            for i, (v, name, col, mk) in enumerate(methods):
                if v in s.index:
                    ax.plot(j + (i - 2) * 0.12, s.loc[v, f"{m}_mean"] * k, mk, color=col, ms=5, mfc=col if v.startswith("sp_main") or v == "rbf_svm" else SURFACE, mew=1.2,
                            label=name if j == 0 else None)
        ax.set_xticks(range(len(subs))); ax.set_xticklabels([l for _, l in subs], rotation=20, ha="right", fontsize=7)
        ax.set_ylabel(lab); ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.05))
    fig.text(0.99, -0.12, "mean over 15 gene-disjoint folds of each data set; filled: main methods", ha="right", fontsize=6.3, color=INK2)
    save(fig, "final_robustness.png")


def fig_reliability():
    p = RES / "final_10k_seed0_calib_pooled.csv.gz"
    if not p.exists():
        return
    d = pd.read_csv(p)
    show = [("sp_main", "SP-SVM main (logistic final)", ORANGE, "-"), ("sp_main_rbf_final_platt", "SP-SVM main, RBF final + Platt", ORANGE, "--"),
            ("logistic_regression", "Logistic regression", BLUE, "-"), ("rbf_svm_platt", "RBF-SVM + Platt", BLUE, "--")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw={"wspace": 0.3, "width_ratios": [1.2, 1]})
    a, b = axes
    a.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
    edges = np.linspace(0, 1, 11)
    for m, lab, col, ls in show:
        x = d[d.method == m]
        bi = np.clip(np.digitize(x.p, edges[1:-1]), 0, 9)
        g = x.groupby(bi).agg(p=("p", "mean"), y=("y", "mean"))
        a.plot(g.p, g.y, ls=ls, marker="o", ms=3.5, lw=1.5, color=col, label=lab)
    a.set_xlabel("mean predicted probability (10 bins)"); a.set_ylabel("observed share pathogenic"); a.legend(fontsize=6.2, frameon=False)
    x = d[d.method == "sp_main"]
    b.hist([x.p[x.y == 0], x.p[x.y == 1]], bins=20, color=[BLUE, ORANGE], label=["benign", "pathogenic"], stacked=True, rwidth=0.9)
    b.set_xlabel("predicted probability, SP-SVM main"); b.set_ylabel("test variants (pooled)"); b.legend(fontsize=6.3, frameon=False)
    b.grid(axis="x", visible=False)
    save(fig, "final_reliability.png")


def fig_map():
    from run_final import MAIN_G, load
    from spsvm.estimator import SequentialProjectionSVM
    df, X, y, genes = load("10k_seed0")
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, genes))
    m = SequentialProjectionSVM(MAIN_G, final="logreg", random_state=0).fit(X[tr], y[tr], groups=genes[tr])
    z1, z2 = m.stage_transform(X[te])
    yt = y[te]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw={"wspace": 0.42, "width_ratios": [1, 1, 0.75]})
    for ax, z, t in ((axes[0], z1, "(a) stage 1: conservation"), (axes[1], z2, "(b) stage 2: + allele freq., protein")):
        o = rng.permutation(len(yt))
        ax.scatter(z[o, 0], z[o, 1], s=3, c=np.where(yt[o] == 1, ORANGE, BLUE), alpha=0.55, lw=0, rasterized=True)
        ax.set_title(t, fontsize=7.5, loc="left", color=INK)
        ax.set_xlabel("coordinate 1: stage-SVM score f_t"); ax.set_ylabel("coordinate 2: linear direction")
    w, b0 = m.final_.coef_.ravel(), m.final_.intercept_[0]
    xs = np.linspace(*axes[1].get_xlim(), 50)
    if abs(w[1]) > 1e-9:
        axes[1].plot(xs, -(b0 + w[0] * xs) / w[1], color=INK, lw=1.0, ls="--")
        axes[1].set_ylim(np.percentile(z2[:, 1], [0.5, 99.5]) + np.array([-0.5, 0.5]))
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="benign"), Line2D([], [], marker="o", ls="", color=ORANGE, label="pathogenic")],
                   fontsize=6.3, frameon=False, loc="upper left")
    p2 = m.final_.predict_proba(z2)[:, 1]
    right1, right2 = (z1[:, 0] > 0) == (yt == 1), (p2 > 0.5) == (yt == 1)
    flips = np.flatnonzero(right1 != right2)
    ex = []
    for cls in (0, 1):
        for mask, k in ((~right1 & right2, 2), (right1 & ~right2, 1), (right1 & right2, 2)):
            pool = np.flatnonzero(mask & (yt == cls))
            ex += list(rng.choice(pool, size=min(k, len(pool)), replace=False))
    c = axes[2]
    for i in ex:
        c.plot([1, 2], [z1[i, 0], z2[i, 0]], "-o" if right2[i] else "--o", ms=3.5, lw=1.2, color=ORANGE if yt[i] else BLUE, alpha=0.9)
    c.axhline(0, color=INK2, lw=0.8)
    c.set_xticks([1, 2]); c.set_xticklabels(["stage 1", "stage 2"]); c.set_xlim(0.7, 2.3)
    c.set_ylabel("stage score f_t"); c.set_title("(c) ten held-out variants", fontsize=7.5, loc="left", color=INK)
    c.text(0.02, 0.02, "dashed: wrong after stage 2", transform=c.transAxes, fontsize=6, color=INK2)
    c.grid(axis="x", visible=False)
    fig.text(0.99, -0.07, f"repeat 0, fold 0: {len(yt)} held-out variants from genes not seen in training; dashed line in (b): decision boundary of the final classifier", ha="right", fontsize=6.2, color=INK2)
    save(fig, "final_map.png")
    corr = [float(np.corrcoef(z[:, 0], z[:, 1])[0, 1]) for z in (z1, z2)]
    pd.DataFrame({"stage": [1, 2], "coord_correlation": corr, "n_test": len(yt),
                  "balanced_accuracy": [float(np.mean([right1[yt == c].mean() for c in (0, 1)])), float(np.mean([right2[yt == c].mean() for c in (0, 1)]))],
                  "flips_corrected": [np.nan, int((~right1 & right2).sum())], "flips_broken": [np.nan, int((right1 & ~right2).sum())]}).to_csv(RES / "final_map_stats.csv", index=False)


def fig_cover():
    """Stage-2 map of the main SP-SVM alone (repeat 0, fold 0), for the cover slide of the final deck."""
    from run_final import MAIN_G, load
    from spsvm.estimator import SequentialProjectionSVM
    df, X, y, genes = load("10k_seed0")
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, genes))
    m = SequentialProjectionSVM(MAIN_G, final="logreg", random_state=0).fit(X[tr], y[tr], groups=genes[tr])
    z = m.transform(X[te]); yt = y[te]
    o = np.random.default_rng(0).permutation(len(yt))
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.scatter(z[o, 0], z[o, 1], s=4, c=np.where(yt[o] == 1, ORANGE, BLUE), alpha=0.6, lw=0, rasterized=True)
    w, b0 = m.final_.coef_.ravel(), m.final_.intercept_[0]
    xs = np.linspace(*ax.get_xlim(), 50)
    ax.plot(xs, -(b0 + w[0] * xs) / w[1], color=INK, lw=1.0, ls="--")
    ax.set_ylim(np.percentile(z[:, 1], [0.5, 99.5]) + np.array([-0.5, 0.5]))
    ax.set_xlabel("stage score"); ax.set_ylabel("linear direction")
    save(fig, "final_map_cover.png")


def fig_protocol():
    """Evaluation protocol of the final benchmark (updated copy of report_eval_protocol.png from figures_report.py)."""
    from figures_report import AQUA_F, BLUE_F, GREY_F, NAVY, NAVY_F, ORANGE_F, arrow, box, canvas
    genes = int(pd.read_csv(RES / "clean_data_summary.csv").set_index("data_set").loc["clean_10k_seed0", "genes"])
    w, h = 6.9, 6.3
    fig, ax = canvas(w, h)
    ax.text(0.05, h - 0.1, "Evaluation protocol of the final benchmark", fontsize=9, weight="bold", va="center")
    box(ax, 0.2, h - 1.0, 1.9, 0.7, f"10,000 clean variants\n{genes:,} genes", fill=GREY_F, size=7.4, weight="bold")
    box(ax, 2.5, h - 1.0, 2.2, 0.7, "StratifiedGroupKFold\n5 folds, group = gene,\nrepeated with seeds 0, 1, 2", fill=BLUE_F, edge=BLUE, size=7)
    arrow(ax, 2.1, h - 0.65, 2.5, h - 0.65)
    box(ax, 5.1, h - 1.0, 1.6, 0.7, "15 outer folds\n(3 × 5)", fill=NAVY_F, edge=NAVY, size=7.6, weight="bold", color="white")
    arrow(ax, 4.7, h - 0.65, 5.1, h - 0.65)
    y = h - 2.25
    box(ax, 0.2, y, 3.1, 0.85, "Outer training fold (about 8,000 variants)\nimputers, scalers and all models are\nfitted here only", fill=ORANGE_F, edge=ORANGE, size=7)
    box(ax, 3.6, y, 3.1, 0.85, "Outer test fold (about 2,000 variants)\ngenes never seen in training;\nonly used to score", fill=AQUA_F, edge=AQUA, size=7)
    arrow(ax, 5.9, h - 1.0, 5.9, y + 0.85)
    arrow(ax, 5.9, h - 1.0, 1.75, y + 0.85)
    y2 = y - 1.55
    box(ax, 0.2, y2, 3.1, 1.15, "Fixed settings (baselines, main SP-SVM,\ndesign variants D1-D6): fit on the outer\ntraining fold, predict the outer test fold", fill=GREY_F, size=6.9)
    box(ax, 3.6, y2, 2.75, 1.15, "Nested choices: stage partition,\ngreedy order, C and gamma, by an\ninner StratifiedGroupKFold (3 folds)\ninside the training fold only;\nrefit on the whole training fold", fill=ORANGE_F, edge=ORANGE, size=6.7)
    arrow(ax, 1.75, y, 1.75, y2 + 1.15)
    arrow(ax, 2.9, y, 4.3, y2 + 1.15)
    y3 = y2 - 1.05
    arrow(ax, 6.55, y, 6.55, y3 + 0.7)
    box(ax, 0.2, y3, 6.5, 0.7, "Score on the outer test fold: balanced accuracy, macro-F1, MCC, ROC-AUC; Brier, ECE\n(one row per method, repeat and fold in results/final_*.csv)", fill=AQUA_F, edge=AQUA, size=7.2)
    arrow(ax, 1.75, y2, 1.75, y3 + 0.7)
    arrow(ax, 4.97, y2, 4.97, y3 + 0.7)
    y4 = y3 - 0.95
    box(ax, 0.2, y4, 6.5, 0.7, "Over the 15 folds: mean ± sd; paired Wilcoxon signed-rank tests on the same folds,\nHolm-corrected within a family (baselines vs main SP-SVM; design variants vs reference)", fill=NAVY_F, edge=NAVY, size=6.9, color="white", weight="bold")
    arrow(ax, 3.45, y3, 3.45, y4 + 0.7)
    ax.text(0.2, 0.12, "Then: the main comparison on three disjoint 10k subsamples and on 30k; linear models on all 199,011 clean variants;\nrandom folds once (leakage gap). One software environment throughout.", fontsize=6.4, color=INK2, va="center")
    fig.savefig(FIG / "final_eval_protocol.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote final_eval_protocol.png")


def fig_pipeline():
    """Data path of the final report, one figure (counts from results/clean_funnel.csv and results/clean_data_summary.csv)."""
    from figures_report import pipeline
    fun = pd.read_csv(RES / "clean_funnel.csv").set_index("step").n_after.tolist()
    cs = pd.read_csv(RES / "clean_data_summary.csv").set_index("data_set")
    m = cs.loc["clean_10k_seed0"]
    steps = [
        (1, "ClinVar web search and download", "Germline · B, LB, LP, P · missense · single nucleotide ·\nat least one star · conflicting classifications not requested.\nDownloaded 23 Oct 2026 (TSV, 24 columns).",
         f"{fun[0]:,} variants", "clinvar_download_\n20261022_180912.tsv\n(66 MB, read-only)", "blue"),
        (2, "Annotate with OpenCRAVAT 3.2.3", "Coordinate input (chrom pos + ref alt) from GRCh38 position\nand canonical SPDI · hg38 · 184 annotators · MANE primary\ntranscript · 781 columns per variant",
         f"{fun[1]:,} variants annotated (R1)", "job 261022-225420\nopencravat_input.\ntxt.sqlite (3.5 GB)", "orange"),
        (3, "Link the labels back by input line", "Join on base__original_line. Label rule:\n'pathogenic' and not 'benign' → 1, 'benign' and not\n'pathogenic' → 0. ClinVar columns never become features.",
         "0 unmatched · labels agree on 208,201 rows", "link_opencravat_\nlabels.py", "orange"),
        (4, "Cleaning standard R2–R6", "One row per input line (−28) · labelled (−19 risk allele)\n· at least one star (−33) · missense on the primary\ntranscript with a gene symbol (−10,549)",
         f"{fun[-1]:,} clean variants · 60,072 P · 138,939 B", "build_clean_\ndataset.py\n→ clean_v2.csv.gz", "aqua"),
        (5, "Features after the circularity audit", "Conservation 9 · allele frequency 12 · protein predictors 8\n(18 predictors audited: 6 removed, 4 held out, 8 kept)\nlog10(AF + 1e-6), log1p(homozygotes)",
         "29 features in 3 ordered groups", "src/spsvm/\nfeature_groups.py", "aqua"),
        (6, "Balanced subsamples", "Main: 5,000 per class, seed 0 · three more 10k draws\ndisjoint from it and each other · 30k · all 199,011\n(linear models only, natural ratio)",
         f"main: {int(m.variants):,} variants · {int(m.genes):,} genes", "draw_clean_\ndisjoint.py", "blue"),
    ]
    pipeline(steps, "final_data_pipeline.png", bh=1.25, gap=0.22)
    print("wrote final_data_pipeline.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["cover", "protocol", "pipeline", "main", "ablations", "d", "robust", "reliability", "map"]
    for w in which:
        globals()[f"fig_{w}"]()
