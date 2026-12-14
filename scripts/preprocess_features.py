"""Apply the column decisions from the EDA and save the processed table.

Rules (see data/clinvar_base_data_s/data_preprocess.md):
  - drop: all-null columns (no values)
  - drop: ClinVar's own annotation (clinvar__*, clinvar_acmg__*), which carries the label
  - drop: constant across every row (no information)
Everything else is kept. Identifiers and knowledge-base families are kept and flagged.
Labels: y = 1 for pathogenic side, 0 for benign side, empty for anything else (kept, unlabelled).
Writes results/column_decisions.csv and data/clinvar_base_data_s/processed_features.csv.gz.
"""
import gzip
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data" / "clinvar_base_data_s"
DB = FOLDER / "opencravat_input.txt.sqlite"
LINKED = FOLDER / "annotated_with_clinvar_labels.csv"
EDA = ROOT / "results" / "eda_columns.csv"
DECISIONS = ROOT / "results" / "column_decisions.csv"
OUT = FOLDER / "processed_features.csv.gz"
IDENTIFIERS = {"base__uid", "base__chrom", "base__pos", "base__ref_base", "base__alt_base",
               "base__hugo", "base__transcript", "base__cchange", "base__achange",
               "base__so", "base__all_mappings", "base__gposend", "base__exonno"}
KNOWLEDGE_BASE = {"omim", "civic", "oncokb", "pharmgkb", "gwas_catalog", "litvar", "litvar_full", "cancer_hotspots"}
CHUNK = 20000


def decide(eda):
    rows = []
    for _, r in eda.iterrows():
        c, fam = r["column"], r["family"]
        if r["nonnull"] == 0:
            rule, reason = "drop", "all null"
        elif fam in ("clinvar", "clinvar_acmg"):
            rule, reason = "drop", "ClinVar's own annotation (label source, leakage)"
        elif r["distinct"] == "1" and r["nonnull"] == r["rows"]:
            rule, reason = "drop", "constant across all rows"
        else:
            rule, reason = "keep", ""
            if c in IDENTIFIERS:
                reason = "identifier, kept for grouping and tracing; not a feature"
            elif fam in KNOWLEDGE_BASE:
                reason = "knowledge-base annotation, pending circularity audit"
        rows.append({"column": c, "family": fam, "decision": rule, "reason": reason})
    return pd.DataFrame(rows)


def label_from_classification(s):
    s = s.fillna("").str.lower()
    pathogenic = s.str.contains("pathogenic") & ~s.str.contains("benign")
    benign = s.str.contains("benign") & ~s.str.contains("pathogenic")
    conflicting = s.str.contains("conflicting")
    return np.select([conflicting, pathogenic, benign], [np.nan, 1.0, 0.0], default=np.nan)


def main():
    dec = decide(pd.read_csv(EDA))
    dec.to_csv(DECISIONS, index=False)
    print(dec.decision.value_counts().to_dict())
    print(dec.reason.value_counts().to_dict())

    keep = dec.loc[dec.decision == "keep", "column"].tolist()
    linked = pd.read_csv(LINKED, dtype={"base__original_line": int}, usecols=["base__original_line", "Germline classification"])
    linked = linked.drop_duplicates("base__original_line").set_index("base__original_line")

    con = sqlite3.connect(DB)
    cols = ", ".join(f'v."{c}"' for c in keep)
    query = f"select {cols}, m.base__original_line from variant v join mapping m on m.base__uid = v.base__uid"
    total = 0
    with gzip.open(OUT, "wt", newline="") as f:
        for i, chunk in enumerate(pd.read_sql(query, con, chunksize=CHUNK)):
            cls = linked.reindex(chunk["base__original_line"].astype(int))["Germline classification"]
            chunk["germline_classification"] = cls.to_numpy()
            chunk["y"] = label_from_classification(cls.reset_index(drop=True))
            chunk.to_csv(f, index=False, header=(i == 0))
            total += len(chunk)
    print("rows written", total, "feature columns kept", len(keep), "->", OUT)


if __name__ == "__main__":
    main()
