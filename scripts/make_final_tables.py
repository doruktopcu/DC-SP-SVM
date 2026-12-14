"""LaTeX table fragments of the final report (docs/final_report/tables/*.tex), all generated from results/*.csv.

Run after scripts/run_final.py, scripts/summarise_final.py and scripts/data_summary_clean.py. Tables that do not depend on the final
benchmark (module versions, pilot) are rebuilt from their own CSVs or copied from the progress report's generated tables.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figures_final import ABL, NAMES  # noqa: E402

RES = ROOT / "results"
OUT = ROOT / "docs" / "final_report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
SUB = "10k_seed0"


def write(name, text):
    (OUT / name).write_text(text + "\n")
    print("wrote", name)


def esc(s):
    return str(s).replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")


def ms(m, s, k=100, nd=2):
    return f"{k * m:.{nd}f} $\\pm$ {k * s:.{nd}f}"


def pf(p):
    if pd.isna(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def dp(d, p, k=100, nd=2):
    if pd.isna(d):
        return "--"
    s = f"{k * d:+.{nd}f}"
    return f"\\textbf{{{s}}} ({pf(p)})" if p < 0.05 else f"{s} ({pf(p)})"


def S(sub=SUB):
    return pd.read_csv(RES / f"final_{sub}_summary.csv")


def row(s, mode, v):
    r = s[(s["mode"] == mode) & (s.variant == v)]
    return None if r.empty else r.iloc[0]


# ------------------------------------------------------------------ data tables
def static():
    for t in ("tab_clean_funnel.tex", "tab_modules.tex", "tab_labels.tex", "tab_review.tex", "tab_consequence.tex"):
        src = ROOT / "docs" / "progress_report" / "tables" / t
        if src.exists():
            shutil.copy(src, OUT / t)
            print("copied", t)


def manifest():
    m = pd.read_csv(RES / "data_manifest.csv")
    role = {"clinvar_download_20261022_180912.tsv": "raw ClinVar export (original)", "opencravat_input.txt": "OpenCRAVAT input (coordinates)",
            "opencravat_input_hgvs.txt": "HGVS input (failed in OpenCRAVAT)", "opencravat_input.txt.sqlite": "OpenCRAVAT result database (original)",
            "annotated_with_clinvar_labels.csv": "annotations linked to ClinVar labels", "processed_features.csv.gz": "after dropping 110 columns",
            "processed_features_v2.csv.gz": "after dropping 96 more columns", "extract_groups.csv.gz": "identifier, label and feature-group columns",
            "subsample_10k_seed0.csv.gz": "earlier 10k subsample (progress report)", "subsample_10k_mis_only_seed0.csv.gz": "earlier missense-only 10k (progress report)",
            "subsample_30k_seed0.csv.gz": "earlier 30k subsample (progress report)", "clean_v2.csv.gz": "clean set, 199,011 variants (R1--R6)",
            "clean_10k_seed0.csv.gz": "main subsample (final benchmark)", "clean_30k_seed0.csv.gz": "30k subsample (final benchmark)",
            "clean_10k_seed21_disjoint.csv.gz": "disjoint 10k \\#1", "clean_10k_seed22_disjoint.csv.gz": "disjoint 10k \\#2", "clean_10k_seed23_disjoint.csv.gz": "disjoint 10k \\#3"}
    L = ["\\begin{tabular}{@{}lrll@{}}", "\\toprule", "File & MB & SHA-256 (first 16 hex) & Role \\\\", "\\midrule"]
    for _, r in m.iterrows():
        L.append(f"\\scriptsize \\texttt{{{esc(r['file'])}}} & \\scriptsize {r['bytes'] / 1e6:,.1f} & \\scriptsize \\texttt{{{r['sha256'][:16]}}} & \\scriptsize {role.get(r['file'], '')} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_manifest.tex", "\n".join(L))


def datasets():
    d = pd.read_csv(RES / "clean_data_summary.csv").set_index("data_set")
    lab = {"clean_v2": "all clean variants", "clean_10k_seed0": "main 10k (seed 0)", "clean_10k_seed21_disjoint": "disjoint 10k \\#1 (seed 21)",
           "clean_10k_seed22_disjoint": "disjoint 10k \\#2 (seed 22)", "clean_10k_seed23_disjoint": "disjoint 10k \\#3 (seed 23)", "clean_30k_seed0": "30k (seed 0)"}
    use = {"clean_v2": "linear models", "clean_10k_seed0": "all experiments", "clean_10k_seed21_disjoint": "main comparison",
           "clean_10k_seed22_disjoint": "main comparison", "clean_10k_seed23_disjoint": "main comparison", "clean_30k_seed0": "main comparison"}
    L = ["\\begin{tabular}{@{}lrrrrrrrl@{}}", "\\toprule", "Data set & Variants & P & Genes & 1 var. & B only & P only & both & Used for \\\\", "\\midrule"]
    for k in ["clean_10k_seed0", "clean_10k_seed21_disjoint", "clean_10k_seed22_disjoint", "clean_10k_seed23_disjoint", "clean_30k_seed0", "clean_v2"]:
        r = d.loc[k]
        L.append(f"{lab[k]} & {int(r.variants):,} & {int(r.pathogenic):,} & {int(r.genes):,} & {int(r.genes_one_variant):,} & {int(r.genes_benign_only):,} & "
                 f"{int(r.genes_pathogenic_only):,} & {int(r.genes_both):,} & {use[k]} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_datasets.tex", "\n".join(L))


def group_missing():
    d = pd.read_csv(RES / "clean_data_summary.csv").set_index("data_set")
    L = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Group (features) & \\multicolumn{2}{c}{main 10k subsample} & \\multicolumn{2}{c}{all 199,011 clean} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", " & P & B & P & B \\\\", "\\midrule"]
    for g, name in (("C", "Conservation (9)"), ("A", "Allele frequency (12)"), ("P", "Protein predictors (8)")):
        a, b = d.loc["clean_10k_seed0"], d.loc["clean_v2"]
        L.append(f"{name} & {100 * a[f'{g}_all_missing_pathogenic']:.1f} & {100 * a[f'{g}_all_missing_benign']:.1f} & "
                 f"{100 * b[f'{g}_all_missing_pathogenic']:.1f} & {100 * b[f'{g}_all_missing_benign']:.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_group_missing.tex", "\n".join(L))


def features():
    f = pd.read_csv(RES / "clean_feature_missing.csv")
    names = {"C": "Conservation (stage 1)", "A": "Allele frequency (stage 2 of the main design)", "P": "Protein predictors (stage 2 of the main design)"}
    tr = lambda c: "log10" if c.endswith(("af", "_AF", "_freq", "gvs_all_af", "gvs_max_af")) else ("log1p" if "nhomalt" in c else "none")
    L = ["\\begin{longtable}{@{}llrrrr@{}}",
         "\\caption{The 29 model features. Missing shares (\\%) and medians (of the transformed value, missing excluded) in the main subsample; P: pathogenic or likely pathogenic, B: benign or likely benign. ``Tr.'': transform before modelling.}\\label{tab:features}\\\\",
         "\\toprule", "OpenCRAVAT column & Tr. & Miss.\\ P & Miss.\\ B & Median P & Median B \\\\", "\\midrule", "\\endfirsthead",
         "\\toprule", "OpenCRAVAT column & Tr. & Miss.\\ P & Miss.\\ B & Median P & Median B \\\\", "\\midrule", "\\endhead", "\\bottomrule", "\\endlastfoot"]
    for g, gname in names.items():
        L.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{gname}}}}} \\\\")
        for _, r in f[f.group == g].iterrows():
            L.append(f"\\scriptsize \\texttt{{{esc(r.feature)}}} & \\scriptsize {tr(r.feature)} & \\scriptsize {100 * r.missing_pathogenic:.1f} & \\scriptsize {100 * r.missing_benign:.1f} & "
                     f"\\scriptsize {r.median_pathogenic:.2f} & \\scriptsize {r.median_benign:.2f} \\\\")
    L.append("\\end{longtable}")
    write("tab_features.tex", "\n".join(L))


def pilot():
    p = pd.read_csv(RES / "pilot_reproduction_summary.csv")
    order = ["Linear SVM, all features", "RBF SVM, all features", "PCA-2 + RBF SVM", "PLS-2 + RBF SVM", "SP-SVM (refactored), linear stages, 2D", "SP-SVM (refactored), kernel stages, 2D"]
    pilot_ref = {"Linear SVM, all features": ("96.61", "68.15"), "RBF SVM, all features": ("97.00", "79.28"), "PCA-2 + RBF SVM": ("91.96", "61.09"),
                 "PLS-2 + RBF SVM": ("95.88", "69.53"), "SP-SVM (refactored), linear stages, 2D": ("96.94", "68.35"), "SP-SVM (refactored), kernel stages, 2D": ("96.91", "75.37")}
    L = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Method & \\multicolumn{2}{c}{WDBC (30 features)} & \\multicolumn{2}{c}{Synthetic (150 features)} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", " & pilot & estimator & pilot & estimator \\\\", "\\midrule"]
    for m in order:
        w = p[(p.method == m) & p.dataset.str.startswith("WDBC")].iloc[0]
        s = p[(p.method == m) & p.dataset.str.startswith("Synthetic")].iloc[0]
        L.append(f"{m.replace('SP-SVM (refactored), ', 'SP-SVM, ')} & {pilot_ref[m][0]} & {100 * w['mean']:.2f} & {pilot_ref[m][1]} & {100 * s['mean']:.2f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_pilot.tex", "\n".join(L))


# ------------------------------------------------------------------ result tables
DIM = {"logistic_regression": "29", "linear_svm": "29", "rbf_svm": "29", "gaussian_nb": "29", "rbf_svm_tuned": "29", "logistic_regression_tuned": "29", "linear_svm_tuned": "29",
       "pca2_rbf": "2", "pca3_rbf": "3", "pls2_rbf": "2", "pls3_rbf": "3", "lda1_rbf": "1", "oneshot2_rbf": "2", "oneshot3_rbf": "3", "svm_rfe_2": "2", "svm_rfe_3": "3", "svm_rfe_10": "10",
       "oneshot2_logreg": "2", "oneshot3_logreg": "3", "pls2_logreg": "2", "pca2_logreg": "2", "lda1_logreg": "1",
       "sp_main": "2", "sp_3stage": "2", "d6_1stage": "2", "nested_partition_choice": "2", "sp_main_rbf_final": "2", "sp_main_tuned_C_gamma": "2"}


def main_table():
    s = S()
    blocks = [("SP-SVM (2D map)", [("core", "sp_main"), ("std", "nested_partition_choice"), ("tuned", "sp_main_tuned_C_gamma"), ("core", "sp_3stage"), ("core", "d6_1stage"), ("core", "sp_main_rbf_final")]),
              ("All 29 features", [("core", "logistic_regression"), ("core", "linear_svm"), ("core", "rbf_svm"), ("tuned", "logistic_regression_tuned"), ("tuned", "linear_svm_tuned"),
                                   ("tuned", "rbf_svm_tuned"), ("core", "gaussian_nb")]),
              ("Projection or selection", [("extra", "oneshot2_logreg"), ("extra", "oneshot3_logreg"), ("extra", "pls2_logreg"), ("extra", "lda1_logreg"), ("extra", "pca2_logreg"),
                                           ("core", "oneshot2_rbf"), ("core", "oneshot3_rbf"), ("core", "pls2_rbf"), ("core", "pls3_rbf"), ("core", "lda1_rbf"), ("core", "pca2_rbf"),
                                           ("core", "pca3_rbf"), ("core", "svm_rfe_2"), ("core", "svm_rfe_3"), ("core", "svm_rfe_10")])]
    L = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule", "Method & Dim. & Bal.\\ acc.\\ (\\%) & MCC & ROC-AUC & $\\Delta$ bal.\\ acc.\\ ($p$) & $\\Delta$ AUC$\\times$100 ($p$) \\\\", "\\midrule"]
    for title, items in blocks:
        L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for mode, v in items:
            r = row(s, mode, v)
            if r is None:
                continue
            ref = "\\multicolumn{2}{c}{reference}" if v == "sp_main" else f"{dp(r.get('diff_balanced_accuracy'), r.get('p_holm_balanced_accuracy'))} & {dp(r.get('diff_roc_auc'), r.get('p_holm_roc_auc'))}"
            L.append(f"\\quad {NAMES.get(v, v)} & {DIM.get(v, '')} & {ms(r.balanced_accuracy_mean, r.balanced_accuracy_std)} & {r.mcc_mean:.3f} & {r.roc_auc_mean:.4f} & {ref} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_main.tex", "\n".join(L))


def ablation_table():
    import re
    s = S()
    L = ["\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
         " & Variant & Ref. & Bal.\\ acc.\\ (\\%) & ROC-AUC & corr & $\\Delta$ bal.\\ acc.\\ ($p$) & $\\Delta$ AUC$\\times$100 ($p$) \\\\", "\\midrule"]
    d3 = [("D3 group order", "d3_main_reversed_AP_C", "A+P, then C (2 stages reversed)")]
    d3 += [("D3 group order", f"d3_order_{o}", f"order {', '.join(o)}") for o in ("CPA", "ACP", "APC", "PAC", "PCA")]
    d3 += [("D3 group order", "d3_order_random", "random order per fold"), ("D3 group order", "d3_order_greedy", "greedy order by inner CV")]
    items = [x for x in ABL if not x[0].startswith("D3")]
    i = max(k for k, x in enumerate(items) if x[0].startswith("D2")) + 1
    items = items[:i] + d3 + items[i:]
    last = None
    for sec, v, lab in items:
        r = None
        for mode in ("core", "order"):
            r = row(s, mode, v) if r is None else r
        if r is None:
            continue
        ref = "2 st." if r.get("reference") == "sp_main" else "3 st."
        lab = re.sub(r" \((2|3) stages( reversed)?\)", lambda m: " (reversed)" if m.group(2) else "", lab)
        if sec != last:
            L.append(f"\\addlinespace[2pt]\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{sec}}}}} \\\\")
            last = sec
        corr = "" if pd.isna(r.get("coord_correlation_mean")) else f"{r.coord_correlation_mean:.2f}"
        L.append(f" & {lab} & {ref} & {ms(r.balanced_accuracy_mean, r.balanced_accuracy_std)} & {r.roc_auc_mean:.4f} & {corr} & "
                 f"{dp(r.get('diff_balanced_accuracy'), r.get('p_holm_balanced_accuracy'))} & {dp(r.get('diff_roc_auc'), r.get('p_holm_roc_auc'))} \\\\")
    L.append("\\addlinespace[2pt]\\multicolumn{8}{@{}l}{\\emph{References}} \\\\")
    for v, ref in (("sp_main", "2 st."), ("sp_3stage", "3 st.")):
        r = row(s, "core", v)
        L.append(f" & {NAMES[v]} & {ref} & {ms(r.balanced_accuracy_mean, r.balanced_accuracy_std)} & {r.roc_auc_mean:.4f} & {r.coord_correlation_mean:.2f} & & \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_ablation.tex", "\n".join(L))


def chosen_table():
    s = S()
    L = ["\\begin{tabular}{@{}lp{9.6cm}@{}}", "\\toprule", "Selection (inner CV) & Chosen in the 15 outer folds \\\\", "\\midrule"]
    for mode, v, lab in (("std", "nested_partition_choice", "SP-SVM stage partition"), ("tuned", "sp_main_tuned_C_gamma", "SP-SVM stage $C$, $\\gamma$ multiplier"),
                         ("tuned", "rbf_svm_tuned", "RBF-SVM $C$, $\\gamma$"), ("tuned", "logistic_regression_tuned", "Logistic regression $C$"),
                         ("tuned", "linear_svm_tuned", "Linear SVM $C$"), ("order", "d3_order_greedy", "Greedy group order (3 stages)")):
        r = row(s, mode, v)
        if r is None:
            continue
        txt = r.get("chosen_counts") if isinstance(r.get("chosen_counts"), str) else r.get("order_counts")
        txt = esc(str(txt)).replace("{", "").replace("}", "").replace("'", "")
        L.append(f"{lab} & \\footnotesize {txt} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_chosen.tex", "\n".join(L))


def calib_table():
    p = RES / f"final_{SUB}_calib_summary.csv"
    if not p.exists():
        return
    c = pd.read_csv(p).set_index("method")
    lab = {"sp_main": "SP-SVM main (logistic final)", "sp_main_rbf_final_platt": "SP-SVM main, RBF final + Platt", "sp_3stage": "SP-SVM 3 stages (logistic final)",
           "logistic_regression": "Logistic regression", "linear_svm_platt": "Linear SVM + Platt", "rbf_svm_platt": "RBF-SVM + Platt"}
    L = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule", "Method & Brier & Log loss & ECE & ROC-AUC & $\\Delta$ Brier vs main ($p$) \\\\", "\\midrule"]
    for m, name in lab.items():
        if m not in c.index:
            continue
        r = c.loc[m]
        d = "reference" if m == "sp_main" else dp(r.get("diff_brier_vs_sp_main"), r.get("p_holm_brier"), k=1, nd=4)
        L.append(f"{name} & {r.brier_mean:.4f} & {r.log_loss_mean:.4f} & {r.ece_mean:.4f} & {r.roc_auc_mean:.4f} & {d} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_calib.tex", "\n".join(L))


def robust_table():
    sets = [("10k_seed0", "core", "main 10k"), ("10k_seed21_disjoint", "robust", "disjoint 10k \\#1"), ("10k_seed22_disjoint", "robust", "disjoint 10k \\#2"),
            ("10k_seed23_disjoint", "robust", "disjoint 10k \\#3"), ("30k_seed0", "robust", "30k")]
    ms_ = ["logistic_regression", "linear_svm", "rbf_svm", "sp_main", "sp_3stage", "d6_1stage"]
    L = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule", "Data set & Logistic & Linear SVM & RBF-SVM & \\textbf{SP-SVM 2 st.} & SP-SVM 3 st. & SP-SVM 1 st. \\\\", "\\midrule"]
    Lauc = list(L)
    for sub, mode, lab in sets:
        p = RES / f"final_{sub}_summary.csv"
        if not p.exists():
            continue
        s = pd.read_csv(p)
        cells, cauc = [], []
        for v in ms_:
            r = row(s, mode, v)
            if r is None:
                cells.append("--"); cauc.append("--"); continue
            star = "" if v == "sp_main" else ("$^{*}$" if r.get("p_holm_balanced_accuracy", 1) < 0.05 else "")
            stara = "" if v == "sp_main" else ("$^{*}$" if r.get("p_holm_roc_auc", 1) < 0.05 else "")
            cells.append(f"{100 * r.balanced_accuracy_mean:.2f}{star}")
            cauc.append(f"{r.roc_auc_mean:.4f}{stara}")
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        Lauc.append(f"{lab} & " + " & ".join(cauc) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    Lauc += ["\\bottomrule", "\\end{tabular}"]
    write("tab_robust_ba.tex", "\n".join(L))
    write("tab_robust_auc.tex", "\n".join(Lauc))


def leak_table():
    s = S()
    L = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Method & Gene-disjoint & Random folds & Gap (points) \\\\", "\\midrule"]
    for v in ["logistic_regression", "linear_svm", "rbf_svm", "sp_main", "sp_3stage", "d6_1stage"]:
        a, b = row(s, "core", v), row(s, "leak", v)
        if a is None or b is None:
            continue
        L.append(f"{NAMES[v]} & {100 * a.balanced_accuracy_mean:.2f} & {100 * b.balanced_accuracy_mean:.2f} & {100 * (b.balanced_accuracy_mean - a.balanced_accuracy_mean):+.2f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_leak.tex", "\n".join(L))


def full_table():
    p = RES / "final_v2_summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    pk = RES / "fullk_summary.csv"   # RBF-SVM and SP-SVM on all variants (run_full_kernel.py, summarise_full_kernel.py)
    k = pd.read_csv(pk).set_index("variant") if pk.exists() else None
    blocks = [("No class weights (default threshold)", [("logistic_regression", "Logistic regression"), ("linear_svm", "Linear SVM"),
                                                        ("rbf_svm", "RBF-SVM"), ("sp_main", "SP-SVM, main (2D map)"), ("gaussian_nb", "Gaussian naive Bayes")]),
              ("Balanced class weights", [("logistic_regression_balanced", "Logistic regression"), ("linear_svm_balanced", "Linear SVM"),
                                          ("rbf_svm_balanced", "RBF-SVM"), ("sp_main_balanced", "SP-SVM, main (2D map)")])]
    L = ["\\begin{tabular}{@{}lcccr@{}}", "\\toprule", "Method & Bal.\\ acc.\\ (\\%) & MCC & ROC-AUC & Fit (s) \\\\", "\\midrule"]
    for i, (title, items) in enumerate(blocks):
        L.append(("\\addlinespace\n" if i else "") + f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for v, name in items:
            r = k.loc[v] if k is not None and v in k.index and v.startswith(("rbf", "sp")) else row(s, "full", v)
            if r is None:
                continue
            n = int(r.n_folds) if "n_folds" in r and v.startswith(("rbf", "sp")) and r.n_folds < 15 else None
            fit = f"{r.fit_s_mean:,.0f}" if r.fit_s_mean >= 100 else f"{r.fit_s_mean:.1f}"
            L.append(f"\\quad {name}{f' ({n} folds)' if n else ''} & {ms(r.balanced_accuracy_mean, r.balanced_accuracy_std)} & {r.mcc_mean:.3f} & "
                     f"{r.roc_auc_mean:.4f} & {fit} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_full.tex", "\n".join(L))


def timing_table():
    p = RES / f"final_{SUB}_timing_summary.csv"
    if not p.exists():
        return
    t = pd.read_csv(p).set_index("variant")
    lab = {"linear_svm": "Linear SVM", "logistic_regression": "Logistic regression", "rbf_svm": "RBF-SVM", "pca2_rbf": "PCA-2 + RBF-SVM",
           "d2_main_no_crossfit": "SP-SVM 2 stages, cross-fitting off", "d6_1stage": "SP-SVM 1 stage", "sp_main": "SP-SVM 2 stages (main)", "sp_3stage": "SP-SVM 3 stages"}
    base = t.loc["linear_svm", "fit_s"]
    L = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule", "Method & Fit (s) & $\\times$ linear SVM & Predict 2,000 (s) \\\\", "\\midrule"]
    for v, name in lab.items():
        if v in t.index:
            L.append(f"{name} & {t.loc[v, 'fit_s']:.2f} & {t.loc[v, 'fit_s'] / base:.0f} & {t.loc[v, 'predict_s']:.3f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_timing.tex", "\n".join(L))


def std_table():
    """Pre-benchmark studies on the same folds (run_standard.py): substitution group and stage gamma."""
    f = pd.read_csv(RES / "std_10k_seed0_summary.csv")
    show = [("logistic_regression_29", "Logistic regression, 29 features"), ("logistic_regression_48", "Logistic regression, 48 (+ substitution)"),
            ("rbf_svm_29", "RBF-SVM, 29 features"), ("rbf_svm_48", "RBF-SVM, 48 (+ substitution)"), ("2_stages_C_AP", "SP-SVM C $|$ A+P"),
            ("2_stages_C_APS", "SP-SVM C $|$ A+P+S"), ("3_stages_C_AP_S", "SP-SVM C $|$ A+P $|$ S"), ("4_stages_C_A_P_S", "SP-SVM C, A, P, S"),
            ("gamma_x0.25", "SP-SVM C $|$ A+P+S, $\\gamma\\times0.25$"), ("gamma_x0.5", "\\quad $\\gamma\\times0.5$"), ("gamma_x1.0", "\\quad $\\gamma\\times1$"),
            ("gamma_x2.0", "\\quad $\\gamma\\times2$"), ("gamma_x4.0", "\\quad $\\gamma\\times4$"), ("gamma_nested_choice", "\\quad $\\gamma$ by nested CV")]
    f = f.set_index("variant")
    L = ["\\begin{tabular}{@{}lcc@{}}", "\\toprule", "Model & Bal.\\ acc.\\ (\\%) & ROC-AUC \\\\", "\\midrule"]
    for v, name in show:
        if v in f.index:
            r = f.loc[v]
            L.append(f"{name} & {ms(r.balanced_accuracy_mean, r.balanced_accuracy_std)} & {r.roc_auc_mean:.4f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_negative.tex", "\n".join(L))


def llm_table():
    """Optional exploratory appendix: a local language model on 200 held-out variants (scripts/run_llm_explore.py)."""
    p = RES / "llm_explore_summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p).drop_duplicates(["model", "setting"], keep="last")
    s = s.assign(o=s.setting.map({"identity": 0, "evidence": 1})).sort_values(["model", "o"])
    ref = pd.read_csv(RES / "llm_explore_spsvm_reference.csv")
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(ref), len(ref)) for _ in range(2000)]

    def ba_ci(y, pred):
        from sklearn.metrics import balanced_accuracy_score as bas
        b = [bas(y[i], pred[i]) for i in boot]
        return bas(y, pred), *np.percentile(b, [2.5, 97.5])

    def line(name, inp, y, pred, unparsed):
        ba, lo, hi = ba_ci(y, pred)
        sens, spec = (pred[y == 1] == 1).mean(), (pred[y == 0] == 0).mean()
        return f"{name} & {inp} & {unparsed} & {int((pred == 1).sum())} & {100 * sens:.0f} & {100 * spec:.0f} & {100 * ba:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] \\\\"

    lab = {"identity": "(a) identity", "evidence": "(b) evidence"}
    L = ["\\begin{tabular}{@{}llrrrrc@{}}", "\\toprule",
         "Classifier & Input & Unparsed & Said P & Sens.\\ (\\%) & Spec.\\ (\\%) & Bal.\\ acc.\\ (\\%) [95\\% CI] \\\\", "\\midrule"]
    for _, r in s.iterrows():
        tag = r.model.replace("/", "_").replace(":", "_")
        g = pd.read_csv(RES / f"llm_explore_{tag}.csv")
        g = g[g.setting == r.setting].set_index("row").loc[ref.row]  # same variant order as the reference
        y = g.y.to_numpy()
        pred = np.where(g.pred.to_numpy() < 0, 1 - y, g.pred.to_numpy())  # unparsed counts as wrong
        L.append(line(esc(r.model), lab[r.setting], y, pred, int((g.pred < 0).sum())))
    L.append("\\midrule")
    L.append(line("SP-SVM, 2 stages (main)", "29 features", ref.y.to_numpy(), ref.spsvm_pred.to_numpy(), 0))
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_llm.tex", "\n".join(L))


WIDE_NAMES = {"lr": "Logistic regression", "linear_svm": "Linear SVM", "rbf_svm": "RBF-SVM", "pca2_logreg": "PCA-2 + logistic",
              "pls2_logreg": "PLS-2 + logistic", "oneshot2_logreg": "One-shot 2D SVM proj.\\ + logistic", "sp_1stage": "SP-SVM, 1 stage",
              "sp_domain": "SP-SVM, 5 domain groups", "sp_auto2": "SP-SVM, 2 automatic groups", "sp_auto3": "SP-SVM, 3 automatic groups",
              "sp_auto5": "SP-SVM, 5 automatic groups", "sp_auto8": "SP-SVM, 8 automatic groups",
              "sp_auto_thr": "SP-SVM, automatic, similarity cut", "sp_hybrid": "SP-SVM, hybrid (C, A + 3 automatic)"}
WIDE_FAM = [("conservation", "Conservation"), ("population", "Population frequency"), ("substitution", "Substitution"),
            ("protein_annotation", "Protein annotation"), ("regulatory_context", "Regulatory and genomic context")]


def wide_family_table():
    c = pd.read_csv(RES / "wide_feature_catalogue.csv")
    k = c[c.kept]
    L = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
         "Family & Tier 1 & Tier 2 & Tier 3 & All & In 100 & In 200 & In 300 \\\\", "\\midrule"]
    for g, name in WIDE_FAM:
        h = k[k.group == g]
        L.append(f"{name} & " + " & ".join(str(int((h.tier == t).sum())) for t in (1, 2, 3)) + f" & {len(h)} & "
                 + " & ".join(str(int(h[f'in_{n}'].sum())) for n in (100, 200, 300)) + " \\\\")
    L.append("\\midrule")
    L.append("Total & " + " & ".join(str(int((k.tier == t).sum())) for t in (1, 2, 3)) + f" & {len(k)} & "
             + " & ".join(str(int(k[f'in_{n}'].sum())) for n in (100, 200, 300)) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_wide_families.tex", "\n".join(L))


def wide_table():
    p = RES / f"wide_{SUB}_summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    order = ["lr", "linear_svm", "rbf_svm", "pca2_logreg", "pls2_logreg", "oneshot2_logreg", "sp_1stage", "sp_domain", "sp_auto2", "sp_auto5",
             "sp_auto_thr", "sp_hybrid"]
    L = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{Balanced accuracy (\\%)} & \\multicolumn{3}{c}{ROC-AUC} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "Method & 100 & 200 & 300 & 100 & 200 & 300 \\\\", "\\midrule"]

    def cell(r, m):
        if r is None:
            return "--"
        v = f"{100 * r[f'{m}_mean']:.2f}" if m == "balanced_accuracy" else f"{r[f'{m}_mean']:.4f}"
        p = r.get(f"vs_lr_p_{m}")
        d = r.get(f"vs_lr_diff_{m}")
        if pd.notna(p) and p < 0.05:
            v += "$^{+}$" if d > 0 else "$^{-}$"
        return v

    for v in order:
        rr = {k: (s[(s.k == k) & (s.variant == v)].iloc[0] if not s[(s.k == k) & (s.variant == v)].empty else None) for k in (100, 200, 300)}
        if v == "sp_1stage":
            L.append("\\addlinespace[2pt]")
        L.append(f"{WIDE_NAMES[v]} & " + " & ".join(cell(rr[k], "balanced_accuracy") for k in (100, 200, 300)) + " & "
                 + " & ".join(cell(rr[k], "roc_auc") for k in (100, 200, 300)) + " \\\\")
    L.append("\\midrule")
    L.append("\\multicolumn{7}{@{}l}{\\emph{Reference: the 29 features of the final benchmark, with the eight protein predictors (same folds)}} \\\\")
    for v, name in (("sp_main_29pred", "SP-SVM main, C $|$ A+P"), ("lr_29pred", "Logistic regression"), ("rbf_svm_29pred", "RBF-SVM")):
        r = s[s.variant == v]
        if not r.empty:
            r = r.iloc[0]
            L.append(f"{name} & \\multicolumn{{3}}{{c}}{{{100 * r.balanced_accuracy_mean:.2f}}} & \\multicolumn{{3}}{{c}}{{{r.roc_auc_mean:.4f}}} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_wide.tex", "\n".join(L))


def wide_groups_table():
    p = RES / f"wide_{SUB}_groups_summary.csv"
    if not p.exists():
        return
    g = pd.read_csv(p)
    L = ["\\begin{tabular}{@{}lrccc@{}}", "\\toprule",
         "SP-SVM & Features & Stages (min--max) & ARI with families & Stability (ARI) \\\\", "\\midrule"]
    for v in ("sp_auto2", "sp_auto3", "sp_auto5", "sp_auto8", "sp_auto_thr", "sp_hybrid"):
        for i, (_, r) in enumerate(g[g.variant == v].sort_values("k").iterrows()):
            st = f"{r.n_stages_mean:.0f}" if r.n_stages_min == r.n_stages_max else f"{r.n_stages_mean:.1f} ({r.n_stages_min}--{r.n_stages_max})"
            L.append(f"{WIDE_NAMES[v] if i == 0 else ''} & {r.k} & {st} & {r.ari_domain_mean:.2f} $\\pm$ {r.ari_domain_sd:.2f} & {r.stability_ari_mean:.2f} \\\\")
        L.append("\\addlinespace[2pt]")
    L = L[:-1] + ["\\bottomrule", "\\end{tabular}"]
    write("tab_wide_groups.tex", "\n".join(L))


def wide_extra_table():
    """Follow-ups of the wide study: number of automatic groups (300 features), the 8 predictors added, a second subsample."""
    p = RES / f"wide_{SUB}_summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    t = pd.read_csv(RES / f"wide_{SUB}_tests.csv")

    def r(k, v):
        x = s[(s.k == k) & (s.variant == v)]
        return None if x.empty else x.iloc[0]

    L = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", " & Bal.\\ acc.\\ (\\%) & ROC-AUC & Difference (Holm $p$) \\\\", "\\midrule",
         "\\multicolumn{4}{@{}l}{\\emph{(a) Number of automatic groups, 300 features (difference to logistic regression, balanced accuracy)}} \\\\"]
    for v, lab in (("sp_1stage", "1 stage (all features)"), ("sp_auto2", "2 automatic groups"), ("sp_auto3", "3 automatic groups"), ("sp_auto5", "5 automatic groups"),
                   ("sp_auto8", "8 automatic groups"), ("sp_auto_thr", "similarity cut (18--23 stages)")):
        x = r(300, v)
        if x is None:
            continue
        L.append(f"\\quad {lab} & {100 * x.balanced_accuracy_mean:.2f} & {x.roc_auc_mean:.4f} & {dp(x.get('vs_lr_diff_balanced_accuracy'), x.get('vs_lr_p_balanced_accuracy'))} \\\\")
    pg = t[(t.family == "pred_gain") & (t.metric == "balanced_accuracy")]
    if not pg.empty:
        L += ["\\addlinespace[2pt]", "\\multicolumn{4}{@{}l}{\\emph{(b) The 300 features plus the 8 protein predictors (308; difference to the same method without them)}} \\\\"]
        for _, q in pg.iterrows():
            x = r(300, q.variant)
            name = WIDE_NAMES.get(q.variant.replace("+pred", ""), q.variant)
            L.append(f"\\quad {name} & {100 * x.balanced_accuracy_mean:.2f} & {x.roc_auc_mean:.4f} & {dp(q['diff'], q.p_holm)} \\\\")
    q = RES / "wide_10k_seed21_disjoint_summary.csv"
    if q.exists():
        u = pd.read_csv(q)
        L += ["\\addlinespace[2pt]", "\\multicolumn{4}{@{}l}{\\emph{(c) Second subsample (disjoint 10k \\#1), 300 features (difference to logistic regression)}} \\\\"]
        for v in ("lr", "rbf_svm", "oneshot2_logreg", "sp_1stage", "sp_domain", "sp_auto2", "sp_auto5", "sp_hybrid"):
            x = u[(u.k == 300) & (u.variant == v)]
            if x.empty:
                continue
            x = x.iloc[0]
            L.append(f"\\quad {WIDE_NAMES[v]} & {100 * x.balanced_accuracy_mean:.2f} & {x.roc_auc_mean:.4f} & "
                     f"{dp(x.get('vs_lr_diff_balanced_accuracy'), x.get('vs_lr_p_balanced_accuracy')) if v != 'lr' else 'reference'} \\\\")
        x = u[u.variant == "sp_main_29pred"]
        if not x.empty:
            x = x.iloc[0]
            L.append(f"\\quad \\emph{{SP-SVM main, 29 features with predictors}} & {100 * x.balanced_accuracy_mean:.2f} & {x.roc_auc_mean:.4f} & \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_wide_extra.tex", "\n".join(L))


def deck_numbers():
    """Every number the final deck shows, as docs/final_deck/numbers.json (the deck builder reads it; nothing is typed in the deck)."""
    import json
    s = S()
    out = {"methods": {}, "robust": {}, "calib": {}, "timing": {}, "full": {}, "leak": {}}
    for _, r in s.iterrows():
        key = r.variant if r["mode"] != "leak" else None
        if key is None:
            continue
        out["methods"].setdefault(key, {"ba": round(100 * r.balanced_accuracy_mean, 2), "ba_sd": round(100 * r.balanced_accuracy_std, 2), "auc": round(r.roc_auc_mean, 4),
                                        "mcc": round(r.mcc_mean, 3), "corr": None if pd.isna(r.get("coord_correlation_mean")) else round(r.coord_correlation_mean, 2),
                                        "d_ba": None if pd.isna(r.get("diff_balanced_accuracy")) else round(100 * r.diff_balanced_accuracy, 2),
                                        "p_ba": None if pd.isna(r.get("p_holm_balanced_accuracy")) else float(r.p_holm_balanced_accuracy),
                                        "d_auc": None if pd.isna(r.get("diff_roc_auc")) else round(r.diff_roc_auc, 4),
                                        "p_auc": None if pd.isna(r.get("p_holm_roc_auc")) else float(r.p_holm_roc_auc),
                                        "chosen": r.get("chosen_counts") if isinstance(r.get("chosen_counts"), str) else (r.get("order_counts") if isinstance(r.get("order_counts"), str) else None)})
    for _, r in s[s["mode"] == "leak"].iterrows():
        out["leak"][r.variant] = round(100 * r.balanced_accuracy_mean, 2)
    for sub in ("10k_seed21_disjoint", "10k_seed22_disjoint", "10k_seed23_disjoint", "30k_seed0"):
        p = RES / f"final_{sub}_summary.csv"
        if p.exists():
            t = pd.read_csv(p)
            out["robust"][sub] = {r.variant: {"ba": round(100 * r.balanced_accuracy_mean, 2), "auc": round(r.roc_auc_mean, 4),
                                              "p_ba": None if pd.isna(r.get("p_holm_balanced_accuracy")) else float(r.p_holm_balanced_accuracy),
                                              "d_ba": None if pd.isna(r.get("diff_balanced_accuracy")) else round(100 * r.diff_balanced_accuracy, 2)}
                                  for _, r in t[t["mode"] == "robust"].iterrows()}
    p = RES / f"final_{SUB}_calib_summary.csv"
    if p.exists():
        for _, r in pd.read_csv(p).iterrows():
            out["calib"][r.method] = {"brier": round(r.brier_mean, 6), "ece": round(r.ece_mean, 6), "auc": round(r.roc_auc_mean, 6)}
    p = RES / f"final_{SUB}_timing_summary.csv"
    if p.exists():
        for _, r in pd.read_csv(p).iterrows():
            out["timing"][r.variant] = {"fit": round(r.fit_s, 4), "predict": round(r.predict_s, 4)}
    p = RES / "final_v2_summary.csv"
    if p.exists():
        for _, r in pd.read_csv(p).iterrows():
            out["full"][r.variant] = {"ba": round(100 * r.balanced_accuracy_mean, 2), "auc": round(r.roc_auc_mean, 4)}
    p = RES / f"wide_{SUB}_summary.csv"
    if p.exists():
        w = pd.read_csv(p)
        out["wide"] = {f"{r.variant}@{r.k}": {"ba": round(100 * r.balanced_accuracy_mean, 2), "ba_sd": round(100 * r.balanced_accuracy_std, 2),
                                             "auc": round(r.roc_auc_mean, 4),
                                             "d_lr": None if pd.isna(r.get("vs_lr_diff_balanced_accuracy")) else round(100 * r.vs_lr_diff_balanced_accuracy, 2),
                                             "p_lr": None if pd.isna(r.get("vs_lr_p_balanced_accuracy")) else float(r.vs_lr_p_balanced_accuracy),
                                             "d_pred": None if pd.isna(r.get("pred_gain_diff_balanced_accuracy")) else round(100 * r.pred_gain_diff_balanced_accuracy, 2)}
                       for _, r in w.iterrows()}
        q = RES / f"wide_{SUB}_groups_summary.csv"
        if q.exists():
            out["wide_groups"] = {f"{r.variant}@{r.k}": {"ari": round(r.ari_domain_mean, 2), "stab": round(r.stability_ari_mean, 2), "stages": round(r.n_stages_mean, 1)}
                                  for _, r in pd.read_csv(q).iterrows()}
    # kernel methods on all clean variants (Step 16), decision thresholds without class weights (Step 17), grouping study (Step 18)
    p = RES / "fullk_summary.csv"
    if p.exists():
        out["fullk"] = {r.variant: {"ba": round(100 * r.balanced_accuracy_mean, 2), "auc": round(r.roc_auc_mean, 4), "fit": round(r.fit_s_mean, 1)}
                        for _, r in pd.read_csv(p).iterrows()}
        t = pd.read_csv(RES / "fullk_tests.csv")
        out["fullk_tests"] = {f"{r.family}:{r.metric}:{r.variant}:{r.reference}": {
            "d": round(r["diff"], 4) if r.metric == "roc_auc" else round(100 * r["diff"], 2), "better": int(r.folds_better), "p": float(r.p_holm)}
            for _, r in t.iterrows()}
    p = RES / "thr_summary.csv"
    if p.exists():
        out["thr"] = {f"{r.variant}@{r.rule}": round(100 * r.balanced_accuracy_mean, 2) for _, r in pd.read_csv(p).iterrows()}
        t = pd.read_csv(RES / "thr_tests.csv")
        t = t[t.metric == "balanced_accuracy"]
        out["thr_tests"] = {f"{r.family}:{r.variant}:{r.reference}": {"d": round(100 * r["diff"], 2), "better": int(r.folds_better), "p": float(r.p_holm)}
                            for _, r in t.iterrows()}
    out["grouping"] = {}
    for sub in ("10k_seed0", "10k_seed21_disjoint"):
        p = RES / f"grouping_{sub}_summary.csv"
        if not p.exists():
            continue
        g = pd.read_csv(p).set_index("variant")
        t = pd.read_csv(RES / f"grouping_{sub}_tests.csv")
        t = t[t.metric == "balanced_accuracy"]
        vm = t[t.family == "vs_sp_main"].set_index("variant")
        vr = t[t.family == "vs_random"]
        out["grouping"][sub] = {
            "rows": {v: {"ba": round(100 * r.balanced_accuracy_mean, 2), "auc": round(r.roc_auc_mean, 4),
                         "d": None if v not in vm.index else round(100 * vm.loc[v, "diff"], 2), "p": None if v not in vm.index else float(vm.loc[v, "p_holm"]),
                         "comp": None if pd.isna(r.composition_mode) else r.composition_mode,
                         "share": None if pd.isna(r.composition_mode_share) else round(r.composition_mode_share, 3),
                         "stab": None if pd.isna(r.stability_ari) else round(r.stability_ari, 2),
                         "share_main": None if pd.isna(r.share_main) else round(r.share_main, 3)} for v, r in g.iterrows()},
            "vs_random_min_p": round(float(vr.p_holm.min()), 3), "vs_random_min_d": round(100 * vr["diff"].min(), 2),
            "vs_random_max_d": round(100 * vr["diff"].max(), 2)}
    out["dc"] = {}  # dynamic clustering of features (Step 19)
    for sub in ("10k_seed0", "10k_seed21_disjoint", "10k_seed0_k300", "10k_seed21_disjoint_k300"):
        p = RES / f"grouping_{sub}_dc_summary.csv"
        if not p.exists():
            continue
        g = pd.read_csv(p).set_index("variant")
        t = pd.read_csv(RES / f"grouping_{sub}_dc_tests.csv")
        vm = t[(t.family == "vs_sp_main") & (t.metric == "balanced_accuracy")].set_index("variant")
        num = lambda x, k=3: None if pd.isna(x) else round(float(x), k)
        out["dc"][sub] = {
            "rows": {v: {"ba": round(100 * r.balanced_accuracy_mean, 2), "auc": round(r.roc_auc_mean, 4),
                         "d": None if v not in vm.index else round(100 * vm.loc[v, "diff"], 2), "p": None if v not in vm.index else float(vm.loc[v, "p_holm"]),
                         "comp": None if pd.isna(r.get("composition_mode")) else r.composition_mode, "share": num(r.get("composition_mode_share")),
                         "stab": num(r.get("stability_ari"), 2), "share_3fam": num(r.get("share_3fam")), "share_AP": num(r.get("share_AP")),
                         "runaway": num(r.get("runaway_max"), 1), "stages": num(r.n_stages, 1)}
                     for v, r in g.iterrows() if v.startswith(("dc_", "dcs_", "dcc_", "rand_", "sp_", "logistic", "random_", "auto_"))}}
    d = pd.read_csv(RES / "clean_data_summary.csv").set_index("data_set")
    m = pd.read_csv(RES / "final_map_stats.csv")
    out["data"] = {"clean": int(d.loc["clean_v2", "variants"]), "P": int(d.loc["clean_v2", "pathogenic"]), "B": int(d.loc["clean_v2", "benign"]),
                   "genes": int(d.loc["clean_v2", "genes"]), "main_genes": int(d.loc["clean_10k_seed0", "genes"]),
                   "A_miss_P": round(100 * d.loc["clean_10k_seed0", "A_all_missing_pathogenic"], 1), "A_miss_B": round(100 * d.loc["clean_10k_seed0", "A_all_missing_benign"], 1),
                   "map_n": int(m.n_test[0]), "map_ba1": round(100 * m.balanced_accuracy[0], 1), "map_ba2": round(100 * m.balanced_accuracy[1], 1),
                   "map_fixed": int(m.flips_corrected[1]), "map_broken": int(m.flips_broken[1]), "map_corr1": round(m.coord_correlation[0], 2), "map_corr2": round(m.coord_correlation[1], 2)}
    dst = ROOT / "docs" / "final_deck" / "numbers.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1, default=lambda x: None if isinstance(x, float) and np.isnan(x) else x))
    print("wrote", dst)


GROUPING_KINDS = [("both", "correlation or missingness"), ("values", "correlation"), ("missing", "missingness"),
                  ("interaction", "interaction (supervised)")]


def grouping_table(subs=("10k_seed0", "10k_seed21_disjoint")):
    """Grouping study on the 29 features (Step 18; scripts/run_grouping.py, scripts/summarise_grouping.py): every rule on the main
    subsample and the first disjoint replicate, balanced accuracy and paired difference to the hand-made C | A+P."""
    summ = {s: pd.read_csv(RES / f"grouping_{s}_summary.csv").set_index("variant") for s in subs}
    tests = {}
    for s in subs:
        t = pd.read_csv(RES / f"grouping_{s}_tests.csv")
        tests[s] = t[t.family.isin(["vs_sp_main", "rand_vs_sp_main"]) & (t.metric == "balanced_accuracy")].set_index("variant")
    blocks = [("Hand-made and reference", [("sp_main", "C\\,$|$\\,A+P (main)"), ("sp_3stage", "C\\,$|$\\,A\\,$|$\\,P"),
                                           ("sp_1stage", "one stage, all 29"), ("logistic_regression", "logistic regression")])]
    for shape, title in (("k2", "Automatic, 2 groups"), ("k3", "Automatic, 3 groups"), ("size10", "Automatic, at most 10 per group"),
                         ("size15", "Automatic, at most 15 per group")):
        blocks.append((title, [(f"auto_{k}_{shape}", name) for k, name in GROUPING_KINDS]))
    blocks.append(("Consecutive blocks in family order", [("chunks_size10", "blocks of 10"), ("chunks_size15", "blocks of 15")]))
    blocks.append(("Random partitions (5 draws per fold, averaged)", [("random_k2", "2 groups"), ("random_k3", "3 groups"),
                                                                      ("random_size10", "at most 10 per group"),
                                                                      ("random_size15", "at most 15 per group")]))
    main = subs[0]

    def part(v):
        if v == "logistic_regression":
            return "--"
        if v.startswith("random_"):
            return "random"
        r = summ[main].loc[v]
        comp = str(r.composition_mode).replace(" | ", "\\,$|$\\,")
        n = int(round(r.composition_mode_share * r.n_folds))
        return comp if n == int(r.n_folds) else f"{comp} ({n}/{int(r.n_folds)})"

    def stab(v):
        if v in ("sp_main", "sp_3stage", "sp_1stage"):
            return "fixed"
        r = summ[main].loc[v] if v in summ[main].index else None
        return "--" if r is None or pd.isna(r.get("stability_ari")) else f"{r.stability_ari:.2f}"

    L = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
         " & & & \\multicolumn{2}{c}{Main subsample} & \\multicolumn{2}{c}{Disjoint replicate} \\\\",
         "\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
         "Rule & Stages found (main, most frequent) & Stab. & Bal.\\ acc. & $\\Delta$ ($p$) & Bal.\\ acc. & $\\Delta$ ($p$) \\\\",
         "\\midrule"]
    for title, rows in blocks:
        L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for v, name in rows:
            cells = []
            for s in subs:
                r = summ[s].loc[v]
                cells.append(f"{100 * r.balanced_accuracy_mean:.2f}")
                cells.append("reference" if v == "sp_main" else dp(tests[s].loc[v, "diff"], tests[s].loc[v, "p_holm"]))
            L.append(f"\\quad {name} & {part(v)} & {stab(v)} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_grouping.tex", "\n".join(L))


def dc_table(subs=("10k_seed0", "10k_seed21_disjoint")):
    """Groups by dynamic clustering on the 29 features (Step 19; scripts/run_grouping.py --dc, scripts/summarise_grouping.py --dc):
    balanced accuracy and paired difference to C | A+P (DC rows: Holm within the DC study; references: Table tab_grouping)."""
    summ = {s: pd.read_csv(RES / f"grouping_{s}_dc_summary.csv").set_index("variant") for s in subs}
    tests, ref_tests = {}, {}
    for s in subs:
        t = pd.read_csv(RES / f"grouping_{s}_dc_tests.csv")
        tests[s] = t[t.family.isin(["vs_sp_main", "rand_vs_sp_main"]) & (t.metric == "balanced_accuracy")].set_index("variant")
        t = pd.read_csv(RES / f"grouping_{s}_tests.csv")
        ref_tests[s] = t[(t.family == "vs_sp_main") & (t.metric == "balanced_accuracy")].set_index("variant")
    shapes = [("k2", "2 groups"), ("k3", "3 groups"), ("size10", "at most 10 per group"), ("size15", "at most 15 per group")]
    within = [("main_n2", "C\\,$|$\\,A+P, 2 subgroups each"), ("main_sil", "C\\,$|$\\,A+P, silhouette"),
              ("fam_n2", "C\\,$|$\\,A\\,$|$\\,P, 2 subgroups each"), ("fam_sil", "C\\,$|$\\,A\\,$|$\\,P, silhouette")]
    blocks = [("Hand-made and reference (as in Table~\\ref{tab:grouping})",
               [("sp_main", "C\\,$|$\\,A+P (main)"), ("sp_3stage", "C\\,$|$\\,A\\,$|$\\,P"), ("logistic_regression", "logistic regression"),
                ("auto_both_k3", "correlation or missingness, 3 groups")])]
    for b, bt in (("", "$\\beta=2$"), ("_b4", "$\\beta=4$")):
        blocks.append((f"Free mode, {bt}", [(f"dc_{k}{b}", name) for k, name in shapes]))
    for code, obj in (("dcs", "separation objective (Sabri et al.)"), ("dcc", "compact objective")):
        for b, bt in (("", "$\\beta=2$"), ("_b4", "$\\beta=4$")):
            rows = [(f"{code}_{k}{b}", name) for k, name in within]
            if code == "dcs" and b == "":
                rows.append(("dcs_main_n2_mean", "C\\,$|$\\,A+P, 2 each, mean prototypes"))
            blocks.append((f"Within families, {obj}, {bt}", rows))
    blocks.append(("Every family split into random halves (5 draws per fold, averaged)",
                   [("rand_main_n2", "C\\,$|$\\,A+P"), ("rand_fam_n2", "C\\,$|$\\,A\\,$|$\\,P")]))
    main = subs[0]

    def part(v):
        if v == "logistic_regression":
            return "--"
        if v.startswith(("random_", "rand_")):
            return "random"
        r = summ[main].loc[v]
        comp = str(r.composition_mode).replace(" | ", "\\,$|$\\,")
        n = int(round(r.composition_mode_share * r.n_folds))
        return comp if n == int(r.n_folds) else f"{comp} ({n}/{int(r.n_folds)})"

    def stab(v):
        if v in ("sp_main", "sp_3stage"):
            return "fixed"
        r = summ[main].loc[v] if v in summ[main].index else None
        return "--" if r is None or pd.isna(r.get("stability_ari")) else f"{r.stability_ari:.2f}"

    L = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
         " & & & \\multicolumn{2}{c}{Main subsample} & \\multicolumn{2}{c}{Disjoint replicate} \\\\",
         "\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
         "Rule & Stages found (main, most frequent) & Stab. & Bal.\\ acc. & $\\Delta$ ($p$) & Bal.\\ acc. & $\\Delta$ ($p$) \\\\",
         "\\midrule"]
    for title, rows in blocks:
        L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for v, name in rows:
            cells = []
            for s in subs:
                r = summ[s].loc[v]
                cells.append(f"{100 * r.balanced_accuracy_mean:.2f}")
                tt = tests[s] if v in tests[s].index else ref_tests[s]
                cells.append("reference" if v == "sp_main" else dp(tt.loc[v, "diff"], tt.loc[v, "p_holm"]))
            L.append(f"\\quad {name} & {part(v)} & {stab(v)} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_dc.tex", "\n".join(L))


if __name__ == "__main__":
    which = sys.argv[1:] or ["static", "manifest", "datasets", "group_missing", "features", "pilot", "std_table", "main_table", "ablation_table", "chosen_table",
                             "calib_table", "robust_table", "leak_table", "full_table", "timing_table", "llm_table", "wide_family_table", "wide_table",
                             "wide_groups_table", "wide_extra_table", "grouping_table", "dc_table", "deck_numbers"]
    for w in which:
        try:
            globals()[w]()
        except FileNotFoundError as e:
            print("skipped", w, "(missing", e.filename, ")")
