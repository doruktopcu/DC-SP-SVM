"""Amino-acid substitution features from the protein change (e.g. "p.Glu36Gly") and the DNA bases.

All features are computed per variant from the wild-type and mutant residue and from the reference and alternate
DNA base; nothing is fitted, so they can be built before splitting. No sequence context is used.

Tables (standard, published):
  BLOSUM62: Henikoff and Henikoff 1992 (src/spsvm/blosum62.csv, exported from Biopython).
  Grantham 1974 composition, polarity and volume; distance D = 50.723 * sqrt(1.833 dc^2 + 0.1018 dp^2 + 0.000399 dv^2).
  Kyte and Doolittle 1982 hydropathy. Charge at pH 7 (D, E -1; K, R +1).
"""
from pathlib import Path

import numpy as np
import pandas as pd

THREE = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
         "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}
COMP = dict(S=1.42, R=0.65, L=0.0, P=0.39, T=0.71, A=0.0, V=0.0, G=0.74, I=0.0, F=0.0, Y=0.20, C=2.75, H=0.58, Q=0.89, N=1.33, K=0.33, D=1.38, E=0.92, M=0.0, W=0.13)
POLAR = dict(S=9.2, R=10.5, L=4.9, P=8.0, T=8.6, A=8.1, V=5.9, G=9.0, I=5.2, F=5.2, Y=6.2, C=5.5, H=10.4, Q=10.5, N=11.6, K=11.3, D=13.0, E=12.3, M=5.7, W=5.4)
VOL = dict(S=32, R=124, L=111, P=32.5, T=61, A=31, V=84, G=3, I=111, F=132, Y=136, C=55, H=96, Q=85, N=56, K=119, D=54, E=83, M=105, W=170)
HYD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
CHARGE = {a: 0 for a in "ARNDCQEGHILKMFPSTWYV"}
CHARGE.update(D=-1, E=-1, K=1, R=1)
BLOSUM = pd.read_csv(Path(__file__).with_name("blosum62.csv"), index_col=0)

COLUMNS = ["sub_blosum62", "sub_grantham", "sub_hyd_wt", "sub_hyd_mut", "sub_d_hyd", "sub_vol_wt", "sub_vol_mut", "sub_d_vol",
           "sub_charge_wt", "sub_charge_mut", "sub_pol_wt", "sub_pol_mut", "sub_d_pol", "sub_mut_pro", "sub_wt_gly", "sub_wt_pro",
           "sub_wt_cys", "sub_mut_cys", "sub_transition"]


def grantham(a, b):
    return 50.723 * np.sqrt(1.833 * (COMP[a] - COMP[b]) ** 2 + 0.1018 * (POLAR[a] - POLAR[b]) ** 2 + 0.000399 * (VOL[a] - VOL[b]) ** 2)


def parse_change(achange):
    """Wild-type and mutant one-letter residues from 'p.Glu36Gly'; NaN where the change is not a missense change."""
    s = pd.Series(achange, dtype="object")
    m = s.str.extract(r"^p\.([A-Z][a-z]{2})\d+([A-Z][a-z]{2})$")
    wt, mut = m[0].map(THREE), m[1].map(THREE)
    ok = wt.notna() & mut.notna() & (wt != mut)
    return wt.where(ok), mut.where(ok)


def features(achange, ref_base, alt_base):
    """DataFrame of the 19 substitution features (NaN for variants without a parseable missense change)."""
    wt, mut = parse_change(achange)
    out = pd.DataFrame(index=wt.index, columns=COLUMNS, dtype=float)
    ok = wt.notna()
    w, u = wt[ok], mut[ok]
    out.loc[ok, "sub_blosum62"] = [BLOSUM.loc[a, b] for a, b in zip(w, u)]
    out.loc[ok, "sub_grantham"] = [grantham(a, b) for a, b in zip(w, u)]
    for name, table in (("hyd", HYD), ("vol", VOL), ("pol", POLAR)):
        out.loc[ok, f"sub_{name}_wt"] = w.map(table).astype(float).values
        out.loc[ok, f"sub_{name}_mut"] = u.map(table).astype(float).values
        out.loc[ok, f"sub_d_{name}"] = out.loc[ok, f"sub_{name}_mut"] - out.loc[ok, f"sub_{name}_wt"]
    out.loc[ok, "sub_charge_wt"] = w.map(CHARGE).astype(float).values
    out.loc[ok, "sub_charge_mut"] = u.map(CHARGE).astype(float).values
    for name, mask in (("sub_mut_pro", u == "P"), ("sub_wt_gly", w == "G"), ("sub_wt_pro", w == "P"), ("sub_wt_cys", w == "C"), ("sub_mut_cys", u == "C")):
        out.loc[ok, name] = mask.astype(float).values
    pair = pd.Series(ref_base, dtype="object").str.cat(pd.Series(alt_base, dtype="object"), sep=">")
    out["sub_transition"] = pair.isin(["A>G", "G>A", "C>T", "T>C"]).astype(float).where(pair.notna() & ~pair.str.contains("nan"))
    return out
