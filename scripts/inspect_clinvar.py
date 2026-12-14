"""Inspect the ClinVar + OpenCRAVAT export and write dataset facts.

Writes results/dataset_counts.csv (label filter funnel) and
results/dataset_missingness.csv (coverage per OpenCRAVAT annotator family).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "full_cravat_v3_63k.csv"
RESULTS = ROOT / "results"


def label_from_sig(sig):
    """1 = pathogenic side, 0 = benign side, NaN = drop (conflicting or other)."""
    s = sig.fillna("").str.lower()
    pathogenic = s.str.contains("pathogenic") & ~s.str.contains("benign")
    benign = s.str.contains("benign") & ~s.str.contains("pathogenic")
    conflicting = s.str.contains("conflicting")
    return np.select([conflicting, pathogenic, benign], [np.nan, 1.0, 0.0], default=np.nan)


def main():
    RESULTS.mkdir(exist_ok=True)
    cols = list(pd.read_csv(SRC, nrows=0).columns)
    df = pd.read_csv(SRC, dtype=str, low_memory=False)

    funnel = [("raw rows", len(df))]
    df = df.drop_duplicates()
    funnel.append(("after exact duplicate removal", len(df)))
    df = df[df["base__so"] == "MIS"].copy()
    funnel.append(("missense (base__so == MIS)", len(df)))
    df["y"] = label_from_sig(df["clinvar__sig"])
    funnel.append(("dropped: conflicting or unlabellable", int(df["y"].isna().sum())))
    df = df.dropna(subset=["y"]).drop_duplicates("base__uid")
    funnel.append(("labelled missense, unique uid", len(df)))
    funnel.append(("  positive (P/LP)", int((df["y"] == 1).sum())))
    funnel.append(("  negative (B/LB)", int((df["y"] == 0).sum())))
    funnel.append(("genes (base__hugo)", df["base__hugo"].nunique()))
    funnel.append(("VUS / 'Uncertain significance' rows", int(df["clinvar__sig"].fillna("").str.contains("Uncertain").sum())))
    pd.DataFrame(funnel, columns=["step", "count"]).to_csv(RESULTS / "dataset_counts.csv", index=False)
    for step, n in funnel:
        print(f"{step:40s} {n}")

    families = {}
    for c in cols:
        if "__" in c:
            families.setdefault(c.split("__")[0], []).append(c)
    rows = []
    for fam, fcols in families.items():
        sub = df[fcols].replace("", np.nan)
        rows.append({
            "family": fam,
            "n_cols": len(fcols),
            "frac_rows_any_value": round(sub.notna().any(axis=1).mean(), 4),
            "mean_col_nonnull": round(sub.notna().mean().mean(), 4),
        })
    pd.DataFrame(rows).sort_values("frac_rows_any_value").to_csv(RESULTS / "dataset_missingness.csv", index=False)
    print(f"wrote {RESULTS / 'dataset_missingness.csv'} ({len(rows)} families)")


if __name__ == "__main__":
    main()
