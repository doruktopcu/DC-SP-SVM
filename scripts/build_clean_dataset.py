"""Step 13: the cleaning standard. Applies five ordered, documented rules to the 209,792-row ClinVar export and writes
the clean table (all 52 extract columns + 19 substitution features + label) and balanced subsamples. Originals are untouched.
Run with the framework Python 3.12 (sklearn 1.6.0)."""
import sqlite3, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spsvm import substitution

D = ROOT / "data" / "clinvar_base_data_s"
N_EXPORT = 209_792
lab = pd.read_csv(D / "annotated_with_clinvar_labels.csv", low_memory=False)
grp = pd.read_csv(D / "extract_groups.csv.gz", low_memory=False)
db = sqlite3.connect(f"file:{D / 'opencravat_input.txt.sqlite'}?mode=ro&immutable=1", uri=True)
raw = pd.read_sql("select base__uid, base__achange, base__ref_base, base__alt_base, base__cchange from variant", db)
assert len(raw) == len(lab) == len(grp)

# the three tables are row-aligned (same order, base__uid repeats on the 28 repeated input lines, so it cannot be a key)
assert (lab.base__uid.values == raw.base__uid.values).all() and (lab.base__uid.values == grp.base__uid.values).all()
assert (lab.base__original_line.values == grp.base__original_line.values).all()
df = pd.concat([lab, raw.drop(columns="base__uid"), grp.drop(columns=["base__uid", "base__original_line", "base__hugo"])], axis=1)
s = df["Germline classification"].fillna("").str.lower()
df["label"] = np.where(s.str.contains("pathogenic") & ~s.str.contains("benign"), 1, np.where(s.str.contains("benign") & ~s.str.contains("pathogenic"), 0, np.nan))
print("label agrees with y:", (df["label"].dropna() == df.loc[df["label"].notna(), "y"]).mean())

sub = substitution.features(df["base__achange"], df["base__ref_base"], df["base__alt_base"])
df = pd.concat([df, sub], axis=1)
steps = [("ClinVar export (23.10.2026)", N_EXPORT)]
steps.append(("R1 annotated by OpenCRAVAT (152 not annotated)", len(df)))
keep = ~df["base__original_line"].duplicated()
df = df[keep]; steps.append(("R2 one row per input line (28 repeats removed)", len(df)))
df = df[df["label"].notna()]; steps.append(("R3 labelled P/LP or B/LB (19 'risk allele' only)", len(df)))
df = df[df["Germline review status"] != "no assertion criteria provided"]; steps.append(("R4 at least 1 star (33 zero-star)", len(df)))
df = df[df["base__so"] == "MIS"]; steps.append(("R5 missense on the primary transcript (with gene)", len(df)))
df = df[df["sub_blosum62"].notna()]; steps.append(("R6 parseable amino-acid change", len(df)))
df["label"] = df["label"].astype(int)
out = pd.DataFrame(steps, columns=["step", "n_after"]); out["removed"] = -out["n_after"].diff().fillna(0).astype(int)
print(out.to_string())
clean = df.drop(columns=["y"], errors="ignore")
print("clean:", len(clean), "pos", int(clean.label.sum()), "neg", int((1 - clean.label).sum()), "genes", clean.base__hugo.nunique())
print("review:", clean["Germline review status"].value_counts().to_dict())
clean.to_csv(D / "clean_v2.csv.gz", index=False)
out.to_csv(ROOT / "results" / "clean_funnel.csv", index=False)
for n, seed in ((10_000, 0), (30_000, 0), (10_000, 11), (10_000, 12), (10_000, 13)):
    parts = [clean[clean.label == c].sample(n // 2, random_state=seed) for c in (0, 1)]
    sm = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    sm.to_csv(D / f"clean_{n // 1000}k_seed{seed}.csv.gz", index=False)
    print("subsample", n, seed, "genes", sm.base__hugo.nunique())
