"""Turn the survey output into a final encoding proposal.

Reads results/encoding_plan.csv (from scripts/survey_encoding.py) and applies three
overrides the survey's rules get wrong, writing results/encoding_plan_final.csv.
Nothing is dropped here; the 'review' rows need a decision from the project owner.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "results" / "encoding_plan.csv"
FINAL = ROOT / "results" / "encoding_plan_final.csv"

IDENTIFIER = (r"__(?:transcript|transcript_id|uniprot|uniprot_id|protein_variant|all|all_mappings|"
              r"hugo|gene|cchange|achange|samples|tags|link|pmids|gene_info)$")
ACMG_FLAG = r"__(?:bp4_benign|pp3_pathogenic)$"
RANK_LIKE = r"__(?:rankscore|pval|med|seqs)$"


def main():
    p = pd.read_csv(PLAN)
    p["encoding"] = p.proposed.str.split(":").str[0]
    p["note"] = ""
    ident = p.column.str.contains(IDENTIFIER, regex=True)
    acmg = p.column.str.contains(ACMG_FLAG, regex=True)
    rank = p.column.str.contains(RANK_LIKE, regex=True)

    p.loc[ident, "encoding"] = "exclude: identifier or free text"
    p.loc[ident, "note"] = "kept in table for grouping and tracing, not a feature"
    p.loc[acmg, "encoding"] = "review: candidate drop"
    p.loc[acmg, "note"] = "ACMG-style threshold on the same annotator's score; redundant with the score"
    p.loc[rank & ~acmg, "encoding"] = "review: candidate drop"
    p.loc[rank & ~acmg, "note"] = "rank, p-value or derived copy of a score; redundant if the score is kept"

    p.loc[p.encoding == "multi-valued text", "encoding"] = "multi-hot (split on | or ;)"
    p.loc[p.encoding == "high-cardinality text", "encoding"] = "exclude: identifier or free text"
    p.loc[p.encoding == "text, many levels", "encoding"] = "review: many levels"
    p.loc[p.encoding == "drop", "encoding"] = "drop: no values"
    p.loc[p.encoding == "numeric", "encoding"] = "numeric: impute median + missing indicator, standardise"
    p.loc[p.encoding == "categorical", "encoding"] = "one-hot (rare levels grouped)"

    p[["column", "encoding", "note", "frac_nonnull", "distinct", "top_values"]].to_csv(FINAL, index=False)
    print(p.encoding.value_counts().to_string())


if __name__ == "__main__":
    main()
