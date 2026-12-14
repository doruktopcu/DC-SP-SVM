"""Apply the accepted drop of the 96 candidate columns (ACMG flags and rank/p-value copies).

Reads results/encoding_plan_final.csv, removes every column marked 'review: candidate drop',
and writes data/clinvar_base_data_s/processed_features_v2.csv.gz. The original
processed_features.csv.gz is kept unchanged.
"""
import gzip
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data" / "clinvar_base_data_s"
SRC = FOLDER / "processed_features.csv.gz"
OUT = FOLDER / "processed_features_v2.csv.gz"
PLAN = ROOT / "results" / "encoding_plan_final.csv"
CHUNK = 20000


def main():
    plan = pd.read_csv(PLAN)
    drop = plan.loc[plan.encoding == "review: candidate drop", "column"].tolist()
    print("dropping", len(drop), "columns")
    total = 0
    with gzip.open(OUT, "wt", newline="") as f:
        for i, chunk in enumerate(pd.read_csv(SRC, dtype=str, chunksize=CHUNK, compression="gzip")):
            chunk = chunk.drop(columns=[c for c in drop if c in chunk.columns])
            chunk.to_csv(f, index=False, header=(i == 0))
            total += len(chunk)
    print("rows written", total, "->", OUT)


if __name__ == "__main__":
    main()
