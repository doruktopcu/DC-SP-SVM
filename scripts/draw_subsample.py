"""Draw a balanced subsample for the preliminary experiments.

Reads data/clinvar_base_data_s/extract_groups.csv.gz (unchanged). Keeps labelled rows
(y = 0 or 1) with a gene symbol (needed for gene-disjoint splits), then samples
N_PER_CLASS rows per class with a fixed seed.
Writes data/clinvar_base_data_s/subsample_10k_seed0.csv.gz and results/subsample_counts.csv.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data" / "clinvar_base_data_s"
SRC = FOLDER / "extract_groups.csv.gz"
OUT = FOLDER / "subsample_10k_seed0.csv.gz"
COUNTS = ROOT / "results" / "subsample_counts.csv"
N_PER_CLASS = 5000
SEED = 0


def main():
    df = pd.read_csv(SRC, low_memory=False)
    counts = [("rows in extract", len(df))]
    lab = df[df["y"].isin([0, 1])]
    counts.append(("labelled (y = 0 or 1)", len(lab)))
    no_gene = lab["base__hugo"].isna()
    counts.append(("labelled, no gene symbol (dropped)", int(no_gene.sum())))
    lab = lab[~no_gene]
    for cls, name in [(1, "positive (P/LP)"), (0, "negative (B/LB)")]:
        counts.append((f"available {name}", int((lab["y"] == cls).sum())))
    sub = pd.concat([
        lab[lab["y"] == cls].sample(n=N_PER_CLASS, random_state=SEED) for cls in (1, 0)
    ]).sample(frac=1, random_state=SEED)
    counts.append(("subsample rows", len(sub)))
    counts.append(("subsample positive", int((sub["y"] == 1).sum())))
    counts.append(("subsample negative", int((sub["y"] == 0).sum())))
    counts.append(("subsample genes", sub["base__hugo"].nunique()))
    sub.to_csv(OUT, index=False, compression="gzip")
    pd.DataFrame(counts, columns=["step", "count"]).to_csv(COUNTS, index=False)
    for step, n in counts:
        print(f"{step:40s} {n}")
    print("->", OUT)


if __name__ == "__main__":
    main()
