"""Three more balanced 10k subsamples of the clean set (Step 13) that share no variant with clean_10k_seed0 or with each other.

The clean_10k_seed{11,12,13} files written by build_clean_dataset.py were drawn independently, so they overlap with seed 0.
For the robustness check of the final report the draws must be disjoint: seeds 21, 22, 23 are drawn one after the other from
what is left after removing clean_10k_seed0 and every earlier draw. Genes can repeat across draws (gene-disjointness is a
property of the CV folds inside one draw). Writes data/clinvar_base_data_s/clean_10k_seed{21,22,23}_disjoint.csv.gz and
results/clean_disjoint_draws.csv. Python 3.12.1 / pandas 2.2.3.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "clinvar_base_data_s"

clean = pd.read_csv(D / "clean_v2.csv.gz", low_memory=False)
assert clean.base__uid.is_unique
used = set(pd.read_csv(D / "clean_10k_seed0.csv.gz", usecols=["base__uid"]).base__uid)
rows = [{"draw": "clean_10k_seed0", "n": len(used), "overlap_with_earlier": 0}]
for seed in (21, 22, 23):
    pool = clean[~clean.base__uid.isin(used)]
    parts = [pool[pool.label == c].sample(5000, random_state=seed) for c in (0, 1)]
    sm = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    assert not set(sm.base__uid) & used
    used |= set(sm.base__uid)
    sm.to_csv(D / f"clean_10k_seed{seed}_disjoint.csv.gz", index=False)
    rows.append({"draw": f"clean_10k_seed{seed}_disjoint", "n": len(sm), "overlap_with_earlier": 0, "genes": sm.base__hugo.nunique(),
                 "pathogenic": int((sm.label == 1).sum()), "benign": int((sm.label == 0).sum())})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "results" / "clean_disjoint_draws.csv", index=False)
