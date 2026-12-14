"""Extract the ID, label and feature-group columns from processed_features_v2.

Reads data/clinvar_base_data_s/processed_features_v2.csv.gz (unchanged) and writes
data/clinvar_base_data_s/extract_groups.csv.gz with every row and only the columns
named in src/spsvm/feature_groups.py.
"""
import gzip
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spsvm.feature_groups import GROUPS, ID_COLUMNS, columns  # noqa: E402

FOLDER = ROOT / "data" / "clinvar_base_data_s"
SRC = FOLDER / "processed_features_v2.csv.gz"
OUT = FOLDER / "extract_groups.csv.gz"
CHUNK = 20000


def main():
    with gzip.open(SRC, "rt") as f:
        header = f.readline().rstrip("\n").split(",")
    wanted = ID_COLUMNS + columns(GROUPS)
    missing = [c for c in wanted if c not in header]
    if missing:
        raise SystemExit(f"columns not in {SRC.name}: {missing}")
    total = 0
    with gzip.open(OUT, "wt", newline="") as out:
        for i, chunk in enumerate(pd.read_csv(SRC, usecols=wanted, dtype=str, chunksize=CHUNK, compression="gzip")):
            chunk[wanted].to_csv(out, index=False, header=(i == 0))
            total += len(chunk)
    print("rows", total, "columns", len(wanted), "->", OUT)


if __name__ == "__main__":
    main()
