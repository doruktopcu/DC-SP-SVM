"""Export the BLOSUM62 matrix (Henikoff and Henikoff 1992) from Biopython to src/spsvm/blosum62.csv, so that the
project itself needs no Biopython at run time. Run once with an interpreter that has Biopython."""
from pathlib import Path

import pandas as pd
from Bio.Align import substitution_matrices

AA = list("ARNDCQEGHILKMFPSTWYV")
m = substitution_matrices.load("BLOSUM62")
df = pd.DataFrame([[int(m[a][b]) for b in AA] for a in AA], index=AA, columns=AA)
assert (df.values == df.values.T).all()
out = Path(__file__).resolve().parents[1] / "src" / "spsvm" / "blosum62.csv"
df.to_csv(out)
print("wrote", out, "diagonal W,C,H:", df.loc["W", "W"], df.loc["C", "C"], df.loc["H", "H"], "| L-I:", df.loc["L", "I"], "| D-E:", df.loc["D", "E"])
