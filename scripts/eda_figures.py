"""EDA figures for the mid-report, on all labelled rows of the extract.

Reads data/clinvar_base_data_s/extract_groups.csv.gz (unchanged) and writes:
  figures/eda_class_balance.png
  figures/eda_group_missingness.png   (share of variants missing a whole feature group, by class)
  figures/eda_feature_distributions.png
  results/eda_group_missingness.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spsvm.feature_groups import AF_EPS, GROUPS  # noqa: E402

SRC = ROOT / "data" / "clinvar_base_data_s" / "extract_groups.csv.gz"
FIG = ROOT / "figures"
RES = ROOT / "results"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
BENIGN = "#2a78d6"      # categorical slot 1
PATHOGENIC = "#eb6834"  # categorical slot 2
CLASSES = [(0, "Benign / likely benign", BENIGN), (1, "Pathogenic / likely pathogenic", PATHOGENIC)]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
})


def class_balance(df):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    counts = [int((df["y"] == c).sum()) for c, _, _ in CLASSES]
    labels = [name for _, name, _ in CLASSES]
    bars = ax.barh(labels, counts, color=[col for _, _, col in CLASSES], height=0.5)
    for b, n in zip(bars, counts):
        ax.text(b.get_width() + max(counts) * 0.01, b.get_y() + b.get_height() / 2, f"{n:,}",
                va="center", color=INK, fontsize=12)
    ax.set_xlim(0, max(counts) * 1.25)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_xlabel("Variants")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Labelled missense variants by class", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "eda_class_balance.png", dpi=200)
    plt.close(fig)


def group_missingness(df):
    rows = []
    for g, cols in GROUPS.items():
        whole = df[cols].isna().all(axis=1)
        for c, name, _ in CLASSES:
            m = df["y"] == c
            rows.append({"group": g, "class": name, "n": int(m.sum()),
                         "frac_whole_group_missing": round(float(whole[m].mean()), 4)})
        rows.append({"group": g, "class": "all labelled", "n": len(df),
                     "frac_whole_group_missing": round(float(whole.mean()), 4)})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "eda_group_missingness.csv", index=False)

    groups = list(GROUPS)
    x = np.arange(len(groups))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (c, name, col) in enumerate(CLASSES):
        vals = [out[(out.group == g) & (out["class"] == name)].frac_whole_group_missing.iloc[0] * 100 for g in groups]
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, width=w, color=col, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=10, color=INK)
    ax.set_xticks(x, [g.replace("_", " ") for g in groups])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Variants missing the whole group (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Whole-group missingness by class", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "eda_group_missingness.png", dpi=200)
    plt.close(fig)
    return out


def distributions(df):
    panels = [
        ("phylop__phylop100_vert", "phyloP (100 vertebrates)", None),
        ("gerp__gerp_rs", "GERP++ RS", None),
        ("gnomad4__af", "gnomAD v4 allele frequency, log10(AF + 1e-6)", "log"),
        ("alphamissense__am_pathogenicity", "AlphaMissense (kept after the circularity audit)", None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for ax, (col, title, tf) in zip(axes.ravel(), panels):
        v = pd.to_numeric(df[col], errors="coerce")
        if tf == "log":
            v = np.log10(v + AF_EPS)
        lo, hi = np.nanpercentile(v, [0.5, 99.5])
        bins = np.linspace(lo, hi, 50)
        for c, name, colr in CLASSES:
            vals = v[df["y"] == c].dropna()
            ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=2, color=colr,
                    label=f"{name} (n={len(vals):,})")
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.set_ylabel("Density")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, fontsize=10)
    fig.suptitle("Feature distributions by class (missing values excluded)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "eda_feature_distributions.png", dpi=200)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    df = pd.read_csv(SRC, low_memory=False)
    df = df[df["y"].isin([0, 1])].copy()
    print("labelled rows", len(df))
    class_balance(df)
    print(group_missingness(df).to_string(index=False))
    distributions(df)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
