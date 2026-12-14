"""Manifest of the data files behind the report: size, modification time and SHA-256.

Read only. Writes results/data_manifest.csv so the exact dataset version can be identified later.
"""
import hashlib
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "clinvar_base_data_s"
FILES = ["clinvar_download_20261022_180912.tsv", "opencravat_input.txt", "opencravat_input_hgvs.txt",
         "opencravat_input.txt.sqlite", "annotated_with_clinvar_labels.csv", "processed_features.csv.gz",
         "processed_features_v2.csv.gz", "extract_groups.csv.gz", "subsample_10k_seed0.csv.gz",
         "subsample_10k_mis_only_seed0.csv.gz", "subsample_30k_seed0.csv.gz",
         "clean_v2.csv.gz", "clean_10k_seed0.csv.gz", "clean_30k_seed0.csv.gz", "clean_10k_seed21_disjoint.csv.gz",
         "clean_10k_seed22_disjoint.csv.gz", "clean_10k_seed23_disjoint.csv.gz", "wide_v1.csv.gz"]


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def main():
    rows = []
    for name in FILES:
        p = D / name
        st = p.stat()
        rows.append({"file": name, "bytes": st.st_size, "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)),
                     "sha256": sha256(p)})
        print(rows[-1]["file"], rows[-1]["bytes"], rows[-1]["sha256"][:16], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "data_manifest.csv", index=False)


if __name__ == "__main__":
    main()
