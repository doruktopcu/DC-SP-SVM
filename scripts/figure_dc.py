"""Figure of the dynamic-clustering groups (Step 19): what holds each group together.

  python scripts/figure_dc.py   -> figures/final_dc_weights.png, results/dc_weights_fold0.csv

Main subsample, repeat 0, outer fold 0, training rows only. The 29 features are clustered into three groups in the free mode
(spsvm.dc_groups, beta = 4 and beta = 2). (a) For every group, the sum of its adaptive weights over six blocks of profile
variables: the value correlations with the conservation (C), allele-frequency (A) and protein-predictor (P) features, and the
missingness correlations with the same three families. (b) The profiles themselves (rows: features in group order; columns:
the 58 profile variables), which show the blocks the weights pick out.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from figures_final import FIG, GRID, INK, INK2, RES, SURFACE, save  # noqa: E402
from run_final import folds  # noqa: E402
from run_grouping import Setup  # noqa: E402
from spsvm.dc_groups import dc_groups  # noqa: E402

RAMP = LinearSegmentedColormap.from_list("blue", [SURFACE, "#9cc3ee", "#2a78d6", "#123a6b"])
BLOCKS = [("values", "C"), ("values", "A"), ("values", "P"), ("missing", "C"), ("missing", "A"), ("missing", "P")]


def main():
    S = Setup("10k_seed0")
    _, (tr, _) = next(iter(folds(S.X, S.y, S.genes, 0)))
    X, y, p = S.X[tr], S.y[tr], S.p
    fam = S.family
    rows, fits = [], {}
    for beta in (4.0, 2.0):
        g, info = dc_groups(X, y, n_groups=3, beta=beta, return_info=True)
        W = info["weights"]
        lab = S.labels(g)
        order = [int(np.bincount(info["labels"][stage]).argmax()) for stage in g]  # the weight row of every stage
        for s, (stage, k) in enumerate(zip(g, order)):
            name = S.composition([stage])
            for part, f in BLOCKS:
                cols = np.flatnonzero(fam == f) + (0 if part == "values" else p)
                rows.append({"beta": beta, "stage": s + 1, "composition": name, "block": f"{part} {f}", "weight": float(W[k, cols].sum())})
        fits[beta] = (g, info, lab)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "dc_weights_fold0.csv", index=False)

    g, info, lab = fits[4.0]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.0, 1.55]})
    ax = axes[0]
    d4 = df[df.beta == 4.0]
    M = d4.pivot(index="stage", columns="block", values="weight")[[f"{a} {b}" for a, b in BLOCKS]].to_numpy()
    ax.imshow(M, cmap=RAMP, vmin=0, vmax=max(0.6, M.max()), aspect="auto")
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color=SURFACE if M[i, j] > 0.35 else INK)
    ax.set_xticks(range(6), ["C", "A", "P", "C", "A", "P"])
    ax.set_yticks(range(M.shape[0]), [f"group {s}: {c}" for s, c in d4.groupby("stage").composition.first().items()])
    ax.text(1, M.shape[0] - 0.5 + 0.40, "values", ha="center", va="top", fontsize=7, color=INK2)
    ax.text(4, M.shape[0] - 0.5 + 0.40, "missingness", ha="center", va="top", fontsize=7, color=INK2)
    ax.axvline(2.5, color=SURFACE, lw=2)
    ax.set_title("(a) adaptive weights per block (beta = 4)", fontsize=8, loc="left")
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax = axes[1]
    V = info["profiles"]
    rows_order = [c for stage in g for c in stage]
    ax.imshow(V[rows_order], cmap=RAMP, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.grid(False)
    edges = np.cumsum([len(s) for s in g])[:-1] - 0.5
    for e in edges:
        ax.axhline(e, color=INK, lw=0.8)
    for x in (8.5, 20.5, 28.5, 37.5, 49.5):
        ax.axvline(x, color=GRID if x != 28.5 else INK2, lw=0.6 if x != 28.5 else 1.0)
    ax.set_xticks([4, 14.5, 24.5, 33, 43.5, 53.5], ["C", "A", "P", "C", "A", "P"])
    ax.set_yticks([np.mean([i for i in range(len(rows_order)) if rows_order[i] in s]) for s in g],
                  [S.composition([s]) for s in g])
    ax.set_title("(b) feature profiles, rows in group order (values | missingness)", fontsize=8, loc="left")
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    save(fig, "final_dc_weights.png")
    print(df.pivot_table(index=["beta", "stage", "composition"], columns="block", values="weight").round(2).to_string())


if __name__ == "__main__":
    main()
