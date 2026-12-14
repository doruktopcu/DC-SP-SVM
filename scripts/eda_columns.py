"""EDA: profile every column of the OpenCRAVAT variant table, reading in chunks.

Writes results/eda_columns.csv with one row per column: family, non-null count,
numeric share, number of distinct values (capped), most common value and share.
"""
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "clinvar_base_data_s" / "opencravat_input.txt.sqlite"
OUT = ROOT / "results" / "eda_columns.csv"
CHUNK = 20000
CAP = 1000  # distinct values tracked per column


def main():
    con = sqlite3.connect(DB)
    cols = [r[1] for r in con.execute("pragma table_info(variant)")]
    nonnull = Counter(); numeric = Counter(); uniq = {c: set() for c in cols}; capped = set()
    counters = {c: Counter() for c in cols}
    total = 0
    for chunk in pd.read_sql("select * from variant", con, chunksize=CHUNK):
        total += len(chunk)
        for c in cols:
            s = chunk[c]
            nn = s.dropna()
            nonnull[c] += len(nn)
            if len(nn):
                numeric[c] += pd.to_numeric(nn, errors="coerce").notna().sum()
            if c not in capped:
                uniq[c].update(nn.astype(str).unique())
                if len(uniq[c]) > CAP:
                    capped.add(c); uniq[c] = set()
            if c not in capped:
                counters[c].update(nn.astype(str).value_counts().to_dict())
                if len(counters[c]) > CAP:
                    counters[c] = Counter()
    rows = []
    for c in cols:
        n = nonnull[c]
        top, topn = ("", 0)
        if c not in capped and counters[c]:
            top, topn = counters[c].most_common(1)[0]
        family = c.split("__")[0] if "__" in c else ""
        rows.append({
            "column": c,
            "family": family,
            "rows": total,
            "nonnull": n,
            "frac_nonnull": round(n / total, 4),
            "numeric_share": round(numeric[c] / n, 4) if n else np.nan,
            "distinct": f">{CAP}" if c in capped else len(uniq[c]),
            "top_value": top[:60],
            "top_share": round(topn / n, 4) if n and topn else np.nan,
        })
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("rows", total, "columns", len(cols), "wrote", OUT)


if __name__ == "__main__":
    main()
