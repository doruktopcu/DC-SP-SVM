"""Survey the processed feature columns and propose an encoding for each.

Reads data/clinvar_base_data_s/processed_features.csv.gz in chunks (all values as text),
measures how each column's values look, and writes results/encoding_plan.csv.
Rules for the proposal (see data/clinvar_base_data_s/data_preprocess.md):
  numeric            -> impute (median, fitted on train) + missing indicator if sparse, then standardise
  categorical        -> one-hot (rare levels grouped), missing as its own level
  multi-valued text  -> split on '|' or ';', then multi-hot, or max/min over the parts if numeric
  high-cardinality   -> drop (identifier-like free text)
"""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "clinvar_base_data_s" / "processed_features.csv.gz"
OUT = ROOT / "results" / "encoding_plan.csv"
CHUNK = 20000
CAP = 300  # distinct values tracked per column
NON_FEATURES = {"y", "germline_classification", "base__original_line"}


def to_num(s):
    return pd.to_numeric(s, errors="coerce")


def main():
    stats = {}
    total = 0
    for chunk in pd.read_csv(SRC, dtype=str, chunksize=CHUNK, compression="gzip"):
        total += len(chunk)
        for c in chunk.columns:
            if c in NON_FEATURES:
                continue
            st = stats.setdefault(c, {"nonnull": 0, "num": 0, "pipe": 0, "semi": 0, "counter": Counter(), "capped": False})
            s = chunk[c].dropna()
            st["nonnull"] += len(s)
            if len(s):
                st["num"] += int(to_num(s).notna().sum())
                st["pipe"] += int(s.str.contains(r"\|", regex=True).sum())
                st["semi"] += int(s.str.contains(";", regex=False).sum())
                if not st["capped"]:
                    st["counter"].update(s.value_counts().to_dict())
                    if len(st["counter"]) > CAP:
                        st["capped"] = True
                        st["counter"] = Counter()
    rows = []
    for c, st in stats.items():
        n = st["nonnull"]
        frac_nonnull = n / total
        num_share = st["num"] / n if n else np.nan
        pipe_share = st["pipe"] / n if n else 0
        semi_share = st["semi"] / n if n else 0
        distinct = "" if st["capped"] else len(st["counter"])
        top = st["counter"].most_common(3) if not st["capped"] else []
        top_txt = "; ".join(f"{k[:30]} ({v})" for k, v in top)
        if n == 0:
            plan = "drop: no values"
        elif pipe_share > 0.05 or semi_share > 0.05:
            plan = "multi-valued text: split on | or ;, multi-hot or max/min over parts"
        elif num_share >= 0.98:
            plan = "numeric: impute median + missing indicator if sparse, standardise"
        elif st["capped"]:
            plan = "high-cardinality text: drop (review)"
        elif distinct <= 30:
            plan = "categorical: one-hot, rare levels grouped, missing as own level"
        else:
            plan = "text, many levels: review (one-hot top levels or drop)"
        rows.append({"column": c, "frac_nonnull": round(frac_nonnull, 4), "numeric_share": round(num_share, 4) if n else np.nan,
                     "pipe_share": round(pipe_share, 4), "distinct": distinct if distinct != "" else f">{CAP}",
                     "top_values": top_txt, "proposed": plan})
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print("rows", total, "features", len(df))
    print(df.proposed.str.split(":").str[0].value_counts().to_dict())


if __name__ == "__main__":
    main()
