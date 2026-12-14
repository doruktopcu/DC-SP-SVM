"""Merge results/std_10k_seed0_{base,gamma}_r*.csv -> std_10k_seed0_folds.csv and std_10k_seed0_summary.csv (mean, sd, paired Wilcoxon + Holm vs rbf_svm_29)."""
from pathlib import Path
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
R = Path(__file__).resolve().parents[1] / "results"
f = pd.concat([pd.read_csv(p) for p in sorted(R.glob("std_10k_seed0_*_r?.csv"))], ignore_index=True)
f.to_csv(R / "std_10k_seed0_folds.csv", index=False)
s = f.groupby("variant")[["balanced_accuracy", "macro_f1", "mcc", "roc_auc"]].agg(["mean", "std"]); s.columns = [f"{a}_{b}" for a, b in s.columns]; s = s.reset_index()
ref = f[f.variant == "rbf_svm_29"].set_index(["repeat", "fold"]).sort_index()
ps = []
for v in s.variant:
    x = f[f.variant == v].set_index(["repeat", "fold"]).sort_index()
    d = x.balanced_accuracy - ref.balanced_accuracy
    s.loc[s.variant == v, "d_ba_vs_rbf29"] = d.mean(); ps.append(1.0 if v == "rbf_svm_29" or d.abs().sum() == 0 else wilcoxon(x.balanced_accuracy, ref.balanced_accuracy).pvalue)
s["p_vs_rbf29"] = ps; s["p_holm"] = multipletests(ps, method="holm")[1]
s.round(6).to_csv(R / "std_10k_seed0_summary.csv", index=False)
print(s[["variant", "balanced_accuracy_mean", "balanced_accuracy_std", "roc_auc_mean", "mcc_mean", "d_ba_vs_rbf29", "p_holm"]].round(4).to_string(index=False))
print(f[f.variant == "nested_partition_choice"].chosen.value_counts().to_string()); print(f[f.variant == "gamma_nested_choice"].chosen.value_counts().to_string())
print(f.groupby("variant").fit_s.mean().dropna().round(1).to_string())
