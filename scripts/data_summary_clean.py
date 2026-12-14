"""Descriptive statistics of the clean set (Step 13) and of every subsample used in the final report.

Writes results/clean_data_summary.csv (one row per data set: size, classes, genes, gene structure, review status, whole-group
missingness by class) and results/clean_feature_missing.csv (share missing and median of the transformed value per feature and class, clean 10k seed 0).
Python 3.12.1 / pandas 2.2.3.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spsvm.feature_groups import GROUPS  # noqa: E402

D = ROOT / "data" / "clinvar_base_data_s"
SETS = ["v2", "10k_seed0", "10k_seed21_disjoint", "10k_seed22_disjoint", "10k_seed23_disjoint", "30k_seed0"]
GR = {"C": GROUPS["conservation"], "A": GROUPS["allele_frequency"], "P": GROUPS["protein_predictors"]}

rows = []
for s in SETS:
    df = pd.read_csv(D / f"clean_{s}.csv.gz", low_memory=False)
    per = df.groupby("base__hugo").label.agg(["size", "mean"])
    top = per["size"].sort_values(ascending=False)
    rs = df["Germline review status"].str.lower()
    r = {"data_set": f"clean_{s}", "variants": len(df), "pathogenic": int((df.label == 1).sum()), "benign": int((df.label == 0).sum()),
         "genes": len(per), "genes_one_variant": int((per["size"] == 1).sum()), "median_variants_per_gene": float(per["size"].median()),
         "largest_gene": top.index[0], "largest_gene_variants": int(top.iloc[0]), "top10_share": float(top.iloc[:10].sum() / len(df)),
         "genes_benign_only": int((per["mean"] == 0).sum()), "genes_pathogenic_only": int((per["mean"] == 1).sum()),
         "genes_both": int(((per["mean"] > 0) & (per["mean"] < 1)).sum()),
         "single_submitter": float(rs.str.contains("single submitter").mean()), "multiple_submitters": float(rs.str.contains("multiple submitters").mean()),
         "expert_panel": float(rs.str.contains("expert panel").mean()), "practice_guideline": float(rs.str.contains("practice guideline").mean())}
    for g, cols in GR.items():
        allmiss = df[cols].isna().all(axis=1)
        for c, name in ((1, "pathogenic"), (0, "benign")):
            r[f"{g}_all_missing_{name}"] = float(allmiss[df.label == c].mean())
    rows.append(r)
    print(r, flush=True)
pd.DataFrame(rows).to_csv(ROOT / "results" / "clean_data_summary.csv", index=False)

sys.path.insert(0, str(ROOT / "scripts"))
from run_baselines_prelim import load_features  # noqa: E402
df = pd.read_csv(D / "clean_10k_seed0.csv.gz", low_memory=False)
X = load_features(df, ["conservation", "allele_frequency", "protein_predictors"])  # transformed, in group order
fm, j = [], 0
for g, cols in GR.items():
    for c in cols:
        x = pd.Series(X[:, j]); j += 1
        fm.append({"group": g, "feature": c, "missing_pathogenic": float(x[df.label == 1].isna().mean()),
                   "missing_benign": float(x[df.label == 0].isna().mean()),
                   "median_pathogenic": float(x[df.label == 1].median()), "median_benign": float(x[df.label == 0].median())})
pd.DataFrame(fm).to_csv(ROOT / "results" / "clean_feature_missing.csv", index=False)
