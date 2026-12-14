"""Flow charts and data figures for the progress report.

Writes figures/report_data_pipeline_a.png, report_data_pipeline_b.png, report_model_flow.png,
report_stage_detail.png, report_eval_protocol.png and report_gene_structure.png.
Counts in the flow charts are typed from data_preprocess.md, EXTRACTION.md and results/*.csv; the gene
structure figure is computed from the subsample.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d9d8d3"
BLUE, ORANGE, AQUA, NAVY = "#2a78d6", "#eb6834", "#1baf7a", "#14213d"
BLUE_F, ORANGE_F, AQUA_F, GREY_F, NAVY_F = "#e9f1fb", "#fbe3d8", "#e1f4ec", "#f1f0ec", "#14213d"

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "text.color": INK, "font.size": 8})


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fill=GREY_F, edge="#b9b7b0", size=8, weight="normal", color=INK, align="center", lw=1.2, pad=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={pad}", facecolor=fill, edgecolor=edge, linewidth=lw))
    if align == "center":
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, weight=weight, color=color, linespacing=1.25)
    else:
        ax.text(x + 0.1, y + h - 0.08, text, ha="left", va="top", fontsize=size, weight=weight, color=color, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, style="-|>", color=INK2, lw=1.3, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11, color=color, linewidth=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def label(ax, x, y, t, size=7.5, color=INK2, ha="center", weight="normal", style="normal"):
    ax.text(x, y, t, ha=ha, va="center", fontsize=size, color=color, weight=weight, style=style, linespacing=1.2)


# ------------------------------------------------------------------ data pipeline
def pipeline(steps, name, w=6.6, bh=1.12, gap=0.27, top=0.15):
    h = top + len(steps) * (bh + gap) - gap + 0.1
    fig, ax = canvas(w, h)
    y = h - top
    for i, (num, title, body, result, note, col) in enumerate(steps):
        y0 = y - bh
        fill = {"blue": BLUE_F, "orange": ORANGE_F, "aqua": AQUA_F, "grey": GREY_F}[col]
        edge = {"blue": BLUE, "orange": ORANGE, "aqua": AQUA, "grey": "#9a9890"}[col]
        box(ax, 0.1, y0, 4.5, bh, "", fill=fill, edge=edge)
        ax.add_patch(plt.Circle((0.38, y0 + bh - 0.2), 0.14, color=edge))
        ax.text(0.38, y0 + bh - 0.2, str(num), ha="center", va="center", color="white", fontsize=7.5, weight="bold")
        ax.text(0.62, y0 + bh - 0.2, title, ha="left", va="center", fontsize=9.2, weight="bold")
        ax.text(0.22, y0 + bh - 0.42, body, ha="left", va="top", fontsize=7.4, color=INK, linespacing=1.22)
        ax.text(0.22, y0 + 0.1, result, ha="left", va="bottom", fontsize=7.8, weight="bold", color=edge if col != "grey" else INK2)
        box(ax, 4.75, y0, 1.75, bh, note, fill=SURFACE, edge=GRID, size=6.6, color=INK2, align="left", lw=1.0, pad=0.05)
        if i < len(steps) - 1:
            arrow(ax, 2.3, y0, 2.3, y0 - gap + 0.02)
        y = y0 - gap
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def data_pipelines():
    a = [
        (1, "ClinVar web search", "Germline: Benign, Likely benign, Likely pathogenic, Pathogenic\nMissense · single-nucleotide · at least one review star\n(conflicting classifications excluded)",
         "209,792 variants matched", "ClinVar website,\nfilter panel.\nExported 22 Oct 2026\n(server time).", "blue"),
        (2, "Download as TSV", "One row per variant, 24 columns: name, gene, protein change,\nGRCh37/38 position, canonical SPDI, classification, review\nstatus, ...",
         "clinvar_download_20261022_180912.tsv", "66 MB. Raw file is\nnever modified.", "blue"),
        (3, "Build the OpenCRAVAT input", "Keep single-nucleotide variants with a 4-field SPDI and a\nGRCh38 position. One line per variant:\nchrom  pos  +  ref  alt  s0",
         "209,792 → 209,652 lines (140 skipped)", "Skipped: 117 haplotype,\n1 compound heterozygote,\n2 phase unknown,\n20 no single-allele SPDI.", "orange"),
        (4, "Annotate with OpenCRAVAT 3.2.3", "Genome hg38 · all 184 annotators · primary transcript: MANE\nJob 261022-225420 · run time 4,574 s\nOutput: SQLite result database with 781 columns",
         "209,640 unique variants annotated", "opencravat_input.\ntxt.sqlite (3.5 GB).\nRead-only after the run.", "orange"),
        (5, "Link annotations back to ClinVar", "Join on mapping.base__original_line = input line number =\nn-th kept row of the TSV. Checks: chrM vs chrMT naming only;\n28 exact repeats of one variant kept",
         "209,640 matched · 0 unmatched", "scripts/\nlink_opencravat_labels.py\n→ annotated_with_\nclinvar_labels.csv", "aqua"),
        (6, "Define the label y", "'pathogenic' and not 'benign' in the classification text → 1\n'benign' and not 'pathogenic' → 0\nanything else (e.g. 'Likely risk allele') → unlabelled",
         "62,320 positive · 147,301 negative · 19 unlabelled", "scripts/\npreprocess_features.py", "aqua"),
    ]
    pipeline(a, "report_data_pipeline_a.png")
    b = [
        (7, "Profile all 781 columns (EDA)", "Type, share missing and number of distinct values for every\ncolumn, read in chunks of 20,000 rows",
         "76 all-null · 15 constant · 332 text · 373 numeric", "scripts/eda_columns.py\n→ results/\neda_columns.csv", "grey"),
        (8, "Drop columns with no information", "76 all-null + 31 ClinVar-derived columns (they carry the label)\n+ 3 constant sample-tag columns. Nothing is dropped for\nmodel performance.",
         "781 → 671 columns (110 dropped)", "scripts/\npreprocess_features.py\n→ processed_features.\ncsv.gz", "orange"),
        (9, "Drop redundant copies of a score", "46 ACMG-style threshold flags (e.g. pp3_pathogenic) and 50\nrank, p-value, med and seqs copies. The score itself is kept.",
         "671 → 575 columns (147 identifier or free text)", "scripts/\napply_candidate_drops.py\n→ processed_features_\nv2.csv.gz", "orange"),
        (10, "Define ordered feature groups", "Conservation 9 · allele frequency 12 · protein predictors 8,\nafter the circularity audit of 18 predictors (6 removed,\n4 held out, 8 kept). log10(AF + 1e-6) and log1p transforms.",
         "29 features in 3 groups (52-column extract)", "src/spsvm/\nfeature_groups.py\nscripts/extract_groups.py", "aqua"),
        (11, "Draw a balanced subsample", "Drop 794 labelled variants without a gene symbol, then\nsample 5,000 per class (seed 0). Gene is the CV group.",
         "10,000 variants · 3,975 genes", "scripts/\ndraw_subsample.py\n→ subsample_10k_\nseed0.csv.gz", "aqua"),
        (12, "Inside each training fold only", "Median imputation + missing-value indicators, then\nstandardisation, fitted on the training fold.",
         "model input", "Applied by the\nestimator at every\nstage.", "blue"),
    ]
    pipeline(b, "report_data_pipeline_b.png")


# ------------------------------------------------------------------ model flow
def model_flow():
    w, h = 6.9, 6.5
    fig, ax = canvas(w, h)
    # ---- panel A: training
    ax.text(0.05, h - 0.12, "(a) Training on one training fold", fontsize=9, weight="bold", va="center")
    xs, sw = [0.3, 2.1, 3.9], 1.45
    groups = ["Conservation\n9 scores", "Allele frequency\n12 features", "Protein predictors\n8 scores"]
    names = ["Stage 1", "Stage 2", "Stage 3"]
    sub = ["fit on x_B1", "fit on [z1, x_B2]", "fit on [z2, x_B3]"]
    y_in, y_st = h - 1.0, h - 2.15
    for x, g, n, t in zip(xs, groups, names, sub):
        box(ax, x, y_in, sw, 0.5, g, fill=GREY_F, size=7.2)
        arrow(ax, x + sw / 2, y_in, x + sw / 2, y_st + 0.8)
        box(ax, x, y_st, sw, 0.8, n + "\n" + t, fill=BLUE_F, edge=BLUE, size=7.6, weight="bold")
    for k in range(2):
        arrow(ax, xs[k] + sw, y_st + 0.4, xs[k + 1], y_st + 0.4)
        label(ax, xs[k] + sw + 0.175, y_st + 0.62, f"z{k + 1}", 7.5)
    box(ax, 5.7, y_st, 1.15, 0.8, "Final\nclassifier g", fill=NAVY_F, edge=NAVY, size=7.6, weight="bold", color="white")
    arrow(ax, xs[2] + sw, y_st + 0.4, 5.7, y_st + 0.4)
    label(ax, xs[2] + sw + 0.175, y_st + 0.62, "z3", 7.5)
    box(ax, 5.7, y_in, 1.15, 0.5, "labels y,\ngene groups", fill=GREY_F, size=7)
    arrow(ax, 6.275, y_in, 6.275, y_st + 0.8)
    y_note = y_st - 1.0
    box(ax, 0.3, y_note, 6.55, 0.78,
        "Cross-fitting: the z_t handed to the next stage is built from out-of-fold SVM scores\n"
        "(5 folds, grouped by gene), so a stage never receives scores that an SVM computed on its own\n"
        "training points. Each stage SVM is also refit on the whole training fold; that refit model is\n"
        "the one used for held-out variants.",
        fill=ORANGE_F, edge=ORANGE, size=6.9, align="left", lw=1.0)
    for x in xs:
        arrow(ax, x + sw / 2, y_note + 0.78, x + sw / 2, y_st, color=ORANGE, ls="--")
    # ---- panel B: prediction
    yb = 1.95
    ax.text(0.05, y_note - 0.3, "(b) Prediction for a held-out variant (its gene was never seen in training)", fontsize=9, weight="bold", va="center")
    ytop = y_note - 1.45
    box(ax, 0.3, ytop, 1.05, 0.85, "Test variant\nx = (x_B1,\nx_B2, x_B3)", fill=GREY_F, size=7)
    bx = [1.6, 3.2, 4.8]
    bw = 1.3
    for k, x in enumerate(bx):
        box(ax, x, ytop, bw, 0.85, f"Stage {k + 1}\n(refit model)\nuses x_B{k + 1}", fill=BLUE_F, edge=BLUE, size=7.3, weight="bold")
    arrow(ax, 1.35, ytop + 0.425, bx[0], ytop + 0.425)
    for k in range(2):
        arrow(ax, bx[k] + bw, ytop + 0.425, bx[k + 1], ytop + 0.425)
        label(ax, bx[k] + bw + 0.15, ytop + 0.65, f"z{k + 1}", 7.5)
    box(ax, 6.4, ytop, 0.45, 0.85, "g", fill=NAVY_F, edge=NAVY, size=9, weight="bold", color="white")
    arrow(ax, bx[2] + bw, ytop + 0.425, 6.4, ytop + 0.425)
    label(ax, bx[2] + bw + 0.15, ytop + 0.65, "z3", 7.5)
    yo = ytop - 1.05
    box(ax, 0.3, yo, 6.55, 0.7,
        "Output: the 2D point z3 (for plotting), the decision score of g and the predicted\n"
        "class (pathogenic or benign). No held-out variant is ever used to fit any part:\n"
        "imputers, scalers, stage SVMs, directions and g all come from the training fold.",
        fill=AQUA_F, edge=AQUA, size=6.9, align="left", lw=1.0)
    arrow(ax, 6.625, ytop, 6.625, yo + 0.7)
    ax.text(0.05, 0.28, "z_t = (stage-SVM score, second direction): a point in 2D.   Solid arrows: data flow.   Dashed arrows: cross-fitting.", fontsize=6.8, color=INK2, va="center")
    fig.savefig(FIG / "report_model_flow.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ------------------------------------------------------------------ one stage in detail
def stage_detail():
    w, h = 6.9, 7.0
    fig, ax = canvas(w, h)
    ax.text(0.05, h - 0.12, "Stage t in detail (training fold)", fontsize=9, weight="bold", va="center")
    box(ax, 0.3, 5.95, 2.4, 0.6, "z_(t-1): 2 numbers per variant\n(out-of-fold; none at stage 1)", fill=BLUE_F, edge=BLUE, size=7)
    box(ax, 3.2, 5.95, 3.4, 0.6, "x_Bt: raw features of group t (|Bt| columns,\nNaN where unknown; log10(AF + 1e-6) and\nlog1p already applied)", fill=GREY_F, size=7)
    box(ax, 3.2, 4.95, 3.4, 0.65, "Imputer: median of the training fold, plus one\nmissing-value indicator for every column that\nhas NaNs in the training fold", fill=ORANGE_F, edge=ORANGE, size=7)
    arrow(ax, 4.9, 5.95, 4.9, 5.6)
    box(ax, 0.3, 3.85, 6.3, 0.65, "Concatenate  [ z_(t-1) ,  imputed x_Bt ,  indicators ]  →  StandardScaler (fitted on the training fold)\n→  a_t,  with dimension 2 + |Bt| + number of indicators", fill=GREY_F, size=7)
    arrow(ax, 1.5, 5.95, 1.5, 4.5)
    arrow(ax, 4.9, 4.95, 4.9, 4.5)
    box(ax, 0.3, 2.35, 3.05, 1.0, "RBF-SVM  (C = 1, gamma = 'scale')\n(a) fit on all training rows: f_t, used for test rows\n(b) 5-fold gene-grouped cross-fitting:\nout-of-fold score f_t^oof for each training row", fill=BLUE_F, edge=BLUE, size=6.7)
    box(ax, 3.55, 2.35, 3.05, 1.0, "Linear SVM on a_t gives a unit vector w_t\npilot: direction fitted on a_t\nresidual option: fitted after regressing a_t on f_t\nd > 2: further directions after deflation", fill=AQUA_F, edge=AQUA, size=6.7)
    arrow(ax, 1.8, 3.85, 1.8, 3.35)
    arrow(ax, 5.1, 3.85, 5.1, 3.35)
    box(ax, 0.9, 1.35, 5.1, 0.6, "z_t = ( f_t(a_t) ,  w_t' a_t )  in R^2\ntraining rows: f_t^oof as first coordinate;  test rows: f_t", fill=NAVY_F, edge=NAVY, size=7.2, weight="bold", color="white")
    arrow(ax, 1.8, 2.35, 2.5, 1.95)
    arrow(ax, 5.1, 2.35, 4.4, 1.95)
    arrow(ax, 3.45, 1.35, 3.45, 1.14)
    ax.text(3.45, 1.02, "→ next stage, or the final classifier g after stage T", ha="center", va="center", fontsize=7, color=INK2)
    box(ax, 0.3, 0.0, 6.3, 0.9,
        "Stored per stage for test time: imputer, scaler, the RBF-SVM fitted on all training rows, and w_t.\n"
        "Why out-of-fold: an SVM's score on its own training points is optimistic, and passing it on would\n"
        "make the next stage over-trust it. Folds are split by gene, so each score comes from a model that\n"
        "never saw that gene. Cost: one stage = 6 RBF-SVM fits (1 full + 5 cross-fit) + 1 linear SVM, so\n"
        "three stages need 18 RBF-SVM fits.",
        fill=GREY_F, size=6.4, align="left", lw=1.0)
    fig.savefig(FIG / "report_stage_detail.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ------------------------------------------------------------------ evaluation protocol
def eval_protocol():
    w, h = 6.9, 6.3
    fig, ax = canvas(w, h)
    ax.text(0.05, h - 0.1, "Evaluation protocol", fontsize=9, weight="bold", va="center")
    box(ax, 0.2, h - 1.0, 1.9, 0.7, "10,000 variants\n3,975 genes", fill=GREY_F, size=7.4, weight="bold")
    box(ax, 2.5, h - 1.0, 2.2, 0.7, "StratifiedGroupKFold\n5 folds, group = gene,\nrepeated with seeds 0, 1, 2", fill=BLUE_F, edge=BLUE, size=7)
    arrow(ax, 2.1, h - 0.65, 2.5, h - 0.65)
    box(ax, 5.1, h - 1.0, 1.6, 0.7, "15 outer folds\n(3 × 5)", fill=NAVY_F, edge=NAVY, size=7.6, weight="bold", color="white")
    arrow(ax, 4.7, h - 0.65, 5.1, h - 0.65)
    y = h - 2.25
    box(ax, 0.2, y, 3.1, 0.85, "Outer training fold (about 8,000 variants)\nimputers, scalers and all models are\nfitted here only", fill=ORANGE_F, edge=ORANGE, size=7)
    box(ax, 3.6, y, 3.1, 0.85, "Outer test fold (about 2,000 variants)\ngenes never seen in training;\nonly used to score", fill=AQUA_F, edge=AQUA, size=7)
    arrow(ax, 5.9, h - 1.0, 5.9, y + 0.85)
    arrow(ax, 5.9, h - 1.0, 1.75, y + 0.85, rad=0.0)
    # fixed settings
    y2 = y - 1.55
    box(ax, 0.2, y2, 3.1, 1.15, "Fixed settings (all baselines, SP-SVM variants):\nfit on the outer training fold with the\ndefault C and gamma; predict the outer\ntest fold", fill=GREY_F, size=6.9)
    box(ax, 3.6, y2, 3.1, 1.15, "Nested choice of the final classifier:\ninner StratifiedGroupKFold (3 folds) inside the\ntraining fold scores logistic regression and\nRBF-SVM by ROC-AUC; the winner is refit on\nthe whole outer training fold", fill=ORANGE_F, edge=ORANGE, size=6.9)
    arrow(ax, 1.75, y, 1.75, y2 + 1.15)
    arrow(ax, 5.15, y, 5.15, y2 + 1.15)
    y3 = y2 - 1.05
    box(ax, 0.2, y3, 6.5, 0.7, "Score on the outer test fold: balanced accuracy, macro-F1, MCC, ROC-AUC\n(one row per method, repeat and fold in results/*.csv)", fill=AQUA_F, edge=AQUA, size=7.2)
    arrow(ax, 1.75, y2, 1.75, y3 + 0.7)
    arrow(ax, 5.15, y2, 5.15, y3 + 0.7)
    y4 = y3 - 0.95
    box(ax, 0.2, y4, 6.5, 0.7, "Over the 15 folds: mean ± sd; paired Wilcoxon signed-rank tests between\nmethods on the same folds, Holm-corrected within each family of comparisons", fill=NAVY_F, edge=NAVY, size=7.0, color="white", weight="bold")
    arrow(ax, 3.45, y3, 3.45, y4 + 0.7)
    ax.text(0.2, 0.12, "All runs of one comparison use the same software versions: the folds StratifiedGroupKFold builds\ndepend on the scikit-learn version.", fontsize=6.6, color=INK2, va="center")
    fig.savefig(FIG / "report_eval_protocol.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ------------------------------------------------------------------ gene structure
def gene_structure():
    sub = pd.read_csv(ROOT / "data" / "clinvar_base_data_s" / "subsample_10k_seed0.csv.gz", low_memory=False, usecols=["base__hugo", "y"])
    per = sub.groupby("base__hugo")["y"].agg(["size", "mean"])
    bins = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 9, "5-9"), (10, 19, "10-19"), (20, 10 ** 6, "20+")]
    counts = [int(((per["size"] >= lo) & (per["size"] <= hi)).sum()) for lo, hi, _ in bins]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
    a.bar([t for *_, t in bins], counts, color=BLUE)
    for i, c in enumerate(counts):
        a.text(i, c + 25, str(c), ha="center", fontsize=7.5)
    a.set_xlabel("variants of the gene in the subsample")
    a.set_ylabel("number of genes")
    a.set_title("(a) Most genes contribute one or two variants", fontsize=8.5, loc="left")
    comp = {"benign only": int((per["mean"] == 0).sum()), "both classes": int(((per["mean"] > 0) & (per["mean"] < 1)).sum()), "pathogenic only": int((per["mean"] == 1).sum())}
    b.bar(["benign\nonly", "both\nclasses", "pathogenic\nonly"], list(comp.values()), color=[BLUE, "#9a9890", ORANGE])
    for i, c in enumerate(comp.values()):
        b.text(i, c + 25, str(c), ha="center", fontsize=7.5)
    b.set_title("(b) Class mix of the genes", fontsize=8.5, loc="left")
    b.tick_params(axis="x", labelsize=7)
    for ax_ in (a, b):
        ax_.spines[["top", "right"]].set_visible(False)
        ax_.tick_params(labelsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "report_gene_structure.png", dpi=220)
    plt.close(fig)



# ------------------------------------------------------------------ reliability diagram
def reliability():
    d = pd.read_csv(ROOT / "results" / "calibration_pooled_predictions.csv.gz")
    names = {"logistic_regression": ("Logistic regression", BLUE), "rbf_svm_platt": ("RBF-SVM + Platt scaling", AQUA),
             "linear_svm_platt": ("Linear SVM + Platt scaling", "#9a9890"), "sp_svm_logistic_final": ("SP-SVM, logistic final", ORANGE)}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 3.2), gridspec_kw={"width_ratios": [1, 1]})
    a.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle="--")
    for k, (lab, col) in names.items():
        x = d[d.method == k]
        bins = pd.qcut(x.p, 10, duplicates="drop")
        g = x.groupby(bins, observed=True).agg(p=("p", "mean"), y=("y", "mean"))
        a.plot(g.p, g.y, marker="o", markersize=3.5, linewidth=1.5, color=col, label=lab)
    a.set_xlabel("predicted probability of pathogenic")
    a.set_ylabel("observed share pathogenic")
    a.set_title("(a) Reliability (10 quantile bins)", fontsize=8.5, loc="left")
    a.legend(frameon=False, fontsize=6.8, loc="upper left")
    x = d[d.method == "sp_svm_logistic_final"]
    b.hist(x.p, bins=30, color=ORANGE)
    b.set_xlabel("predicted probability (SP-SVM, logistic final)")
    b.set_ylabel("variants")
    b.set_title("(b) Predicted probabilities", fontsize=8.5, loc="left")
    for ax_ in (a, b):
        ax_.spines[["top", "right"]].set_visible(False)
        ax_.tick_params(labelsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "report_reliability.png", dpi=220)
    plt.close(fig)

if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    data_pipelines()
    model_flow()
    stage_detail()
    eval_protocol()
    gene_structure()
    reliability()
    print("figures written")
