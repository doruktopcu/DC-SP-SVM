"""Link OpenCRAVAT output rows back to the ClinVar download via the input line order.

opencravat_input.txt was written row by row from the ClinVar TSV, skipping the rows
listed in data/clinvar_base_data_s/EXTRACTION.md. OpenCRAVAT's base__original_line
is the 1-based line number in that input file, so line n maps to the n-th kept TSV row.
Writes data/clinvar_base_data_s/annotated_with_clinvar_labels.csv (git-ignored).
"""
import csv
import sqlite3
from pathlib import Path

import pandas as pd

FOLDER = Path(__file__).resolve().parents[1] / "data" / "clinvar_base_data_s"
TSV = FOLDER / "clinvar_download_20261022_180912.tsv"
DB = FOLDER / "opencravat_input.txt.sqlite"
OUT = FOLDER / "annotated_with_clinvar_labels.csv"


def kept_tsv_rows():
    """Yield the TSV rows in the same order and with the same filter as the input file."""
    with open(TSV, newline="") as f:
        r = csv.reader(f, delimiter="\t")
        h = next(r)
        i = {k: h.index(k) for k in ["GRCh38Chromosome", "GRCh38Location", "Canonical SPDI", "Variant type"]}
        for row in r:
            if row[i["Variant type"]] != "single nucleotide variant":
                continue
            if len(row[i["Canonical SPDI"]].split(":")) != 4:
                continue
            if not row[i["GRCh38Chromosome"]] or not row[i["GRCh38Location"]]:
                continue
            yield row[: len(h)], h


def main():
    rows = []
    header = None
    for row, h in kept_tsv_rows():
        header = h
        rows.append(row)
    print("kept TSV rows", len(rows))
    tsv = pd.DataFrame(rows, columns=header)[["Name", "Gene(s)", "Germline classification", "Germline review status", "VariationID", "Molecular consequence"]]
    tsv.index = range(1, len(tsv) + 1)  # 1-based, matches base__original_line

    con = sqlite3.connect(DB)
    ann = pd.read_sql("""select v.base__uid, m.base__original_line, v.base__hugo, v.base__so, v.clinvar__sig
        from variant v join mapping m on m.base__uid = v.base__uid""", con)
    line = ann["base__original_line"].astype(int)
    for col in tsv.columns:
        ann[col] = line.map(tsv[col])
    print("annotated rows", len(ann), "unmatched to TSV", int(ann["Germline classification"].isna().sum()))
    print("class from TSV", ann["Germline classification"].value_counts().to_dict())
    ann.to_csv(OUT, index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
