"""Generate the LaTeX table fragments used by docs/progress_report/SPSVM_progress_report_full.tex.

Every number comes from a CSV in results/ or from the OpenCRAVAT result metadata, so the report cannot
drift from the data. Writes docs/progress_report/tables/*.tex. Run after the experiments.
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "progress_report" / "tables"
D = ROOT / "data" / "clinvar_base_data_s"
OUT.mkdir(parents=True, exist_ok=True)


def esc(s):
    return str(s).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")


def tt(s):
    return "\\texttt{" + esc(s) + "}"


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def write(name, text):
    (OUT / name).write_text(text)
    print("wrote", name)


# ---------------------------------------------------------------- features (appendix A)
def features():
    f = pd.read_csv(RES / "data_summary_features.csv")
    names = {"conservation": "Conservation (stage 1)", "allele_frequency": "Allele frequency (stage 2)", "protein_predictors": "Protein predictors (stage 3)"}
    tr = {"log10(x + 1e-6)": "log10", "log1p(x)": "log1p", "none": "none"}
    lines = ["\\begin{longtable}{@{}lccrrrr@{}}",
             "\\caption{The 29 model features. Missing shares (\\%) and medians (of the transformed value, missing excluded) are for the 10,000-variant subsample; P = pathogenic or likely pathogenic, B = benign or likely benign. ``Tr.'' is the transform applied before modelling.}\\label{tab:features}\\\\",
             "\\toprule", "OpenCRAVAT column & Tr. & & Miss.\\ P & Miss.\\ B & Median P & Median B \\\\", "\\midrule", "\\endfirsthead",
             "\\toprule", "OpenCRAVAT column & Tr. & & Miss.\\ P & Miss.\\ B & Median P & Median B \\\\", "\\midrule", "\\endhead",
             "\\bottomrule", "\\endlastfoot"]
    for g, gname in names.items():
        lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{gname}}}}} \\\\")
        for _, r in f[f.group == g].iterrows():
            lines.append(f"\\scriptsize {tt(r['column'])} & \\scriptsize {tr[r['transform']]} & & \\scriptsize {pct(r['sub_missing_pos'])} & \\scriptsize {pct(r['sub_missing_neg'])} & "
                         f"\\scriptsize {r['median_pos']:.2f} & \\scriptsize {r['median_neg']:.2f} \\\\")
    lines.append("\\end{longtable}")
    write("tab_features.tex", "\n".join(lines))


def group_missing():
    g = pd.read_csv(RES / "data_summary_group_missing.csv")
    lab = {"conservation": "Conservation (9)", "allele_frequency": "Allele frequency (12)", "protein_predictors": "Protein predictors (8)"}
    lines = ["\\begin{tabular}{lcccc}", "\\toprule", "Group (features) & \\multicolumn{2}{c}{10k subsample} & \\multicolumn{2}{c}{all 209,621 labelled} \\\\",
             " & P & B & P & B \\\\", "\\midrule"]
    for k, name in lab.items():
        s = g[(g.group == k) & (g.data == "sub")].iloc[0]
        a = g[(g.group == k) & (g.data == "all")].iloc[0]
        lines.append(f"{name} & {pct(s.all_missing_pos)} & {pct(s.all_missing_neg)} & {pct(a.all_missing_pos)} & {pct(a.all_missing_neg)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_group_missing.tex", "\n".join(lines))


# ---------------------------------------------------------------- labels and review status
def labels():
    d = pd.read_csv(RES / "data_summary_labels.csv")
    by_cls = d.groupby("Germline classification")["n"].sum().sort_values(ascending=False)
    main = ["Likely benign", "Likely pathogenic", "Benign", "Benign/Likely benign", "Pathogenic", "Pathogenic/Likely pathogenic"]
    tot = int(by_cls.sum())
    lab = {c: ("0 (negative)" if "enign" in c else "1 (positive)") for c in main}
    lines = ["\\begin{tabular}{lrrl}", "\\toprule", "ClinVar germline classification & Variants & Share (\\%) & Label $y$ \\\\", "\\midrule"]
    for c in main:
        lines.append(f"{esc(c)} & {int(by_cls[c]):,} & {100 * by_cls[c] / tot:.2f} & {lab[c]} \\\\")
    rest = by_cls.drop(main)
    unl = int(by_cls.get("Likely risk allele", 0))
    pos_q = int(sum(v for k, v in rest.items() if "athogenic" in k.lower() and "benign" not in k.lower()))
    neg_q = int(sum(v for k, v in rest.items() if "benign" in k.lower() and "pathogenic" not in k.lower()))
    other = int(rest.sum()) - unl - pos_q - neg_q
    lines.append(f"Pathogenic side with qualifiers$^a$ & {pos_q:,} & {100 * pos_q / tot:.2f} & 1 (positive) \\\\")
    lines.append(f"Benign side with qualifiers$^a$ & {neg_q:,} & {100 * neg_q / tot:.2f} & 0 (negative) \\\\")
    lines.append(f"Likely risk allele (only) & {unl:,} & {100 * unl / tot:.2f} & unlabelled \\\\")
    if other:
        lines.append(f"Other & {other:,} & {100 * other / tot:.2f} & unlabelled \\\\")
    lines += ["\\midrule", f"Total annotated rows & {tot:,} & 100.00 & \\\\", "\\bottomrule", "\\end{tabular}"]
    write("tab_labels.tex", "\n".join(lines))
    print("pos_q", pos_q, "neg_q", neg_q, "unlabelled", unl, "other", other)

    r = d.groupby("Germline review status")["n"].sum().sort_values(ascending=False)
    stars = {"criteria provided, single submitter": "1", "criteria provided, multiple submitters, no conflicts": "2", "reviewed by expert panel": "3", "practice guideline": "4", "no assertion criteria provided": "0"}
    lines = ["\\begin{tabular}{lcrr}", "\\toprule", "ClinVar review status & Stars & Variants & Share (\\%) \\\\", "\\midrule"]
    for k, v in r.items():
        lines.append(f"{esc(k)} & {stars.get(k, '?')} & {int(v):,} & {100 * v / tot:.2f} \\\\")
    lines += ["\\midrule", f"Total & & {tot:,} & 100.00 \\\\", "\\bottomrule", "\\end{tabular}"]
    write("tab_review.tex", "\n".join(lines))


# ---------------------------------------------------------------- manifest
def manifest():
    m = pd.read_csv(RES / "data_manifest.csv")
    role = {"clinvar_download_20261022_180912.tsv": "raw ClinVar export (original)", "opencravat_input.txt": "OpenCRAVAT input (coordinates)",
            "opencravat_input_hgvs.txt": "HGVS input (failed in OpenCRAVAT)", "opencravat_input.txt.sqlite": "OpenCRAVAT result database (original)",
            "annotated_with_clinvar_labels.csv": "annotations linked to ClinVar labels", "processed_features.csv.gz": "after dropping 110 columns (671 kept)",
            "processed_features_v2.csv.gz": "after dropping 96 more (575 kept)", "extract_groups.csv.gz": "ID, label and feature-group columns (52)",
            "subsample_10k_seed0.csv.gz": "balanced 10,000-variant subsample",
            "subsample_10k_mis_only_seed0.csv.gz": "missense-only 10,000-variant subsample (sensitivity)", "subsample_30k_seed0.csv.gz": "balanced 30,000-variant subsample (scaling check)"}
    lines = ["\\begin{tabular}{@{}lrll@{}}", "\\toprule", "File & Size (MB) & SHA-256 (first 16 hex) & Role \\\\", "\\midrule"]
    for _, r in m.iterrows():
        lines.append(f"\\scriptsize {tt(r['file'])} & \\scriptsize {r['bytes'] / 1e6:,.1f} & \\scriptsize {tt(r['sha256'][:16])} & \\scriptsize {role[r['file']]} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_manifest.tex", "\n".join(lines))


# ---------------------------------------------------------------- module versions
def modules():
    con = sqlite3.connect(f"file:{D / 'opencravat_input.txt.sqlite'}?mode=ro&immutable=1", uri=True)
    info = dict(con.execute("select * from info").fetchall())
    ver = dict(x.split(":") for x in info["_annotators"].split(","))
    sets = [("Conservation (features)", ["gerp", "phastcons", "phylop", "siphy"]),
            ("Allele frequency (features)", ["gnomad4", "gnomad3", "gnomad", "allofus250k", "regeneron", "alfa", "thousandgenomes", "esp6500", "uk10k_cohort"]),
            ("Protein predictors, kept (features)", ["sift", "provean", "mutation_assessor", "lrt", "eve", "esm1b", "primateai", "alphamissense"]),
            ("Predictors held out (tier B)", ["metasvm", "metalr", "polyphen2", "cadd"]),
            ("Predictors removed (tier C)", ["revel", "vest", "bayesdel", "clinpred", "metarnn", "varity_r"]),
            ("Label source (never a feature)", ["clinvar", "clinvar_acmg"])]
    lines = ["\\begin{tabular}{@{}lp{9.2cm}@{}}", "\\toprule", "Role & OpenCRAVAT module (version) \\\\", "\\midrule"]
    for name, mods in sets:
        lines.append(f"{name} & " + ", ".join(f"{tt(m)} {ver[m]}" for m in mods) + " \\\\")
        lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_modules.tex", "\n".join(lines))
    print({k: info[k] for k in ["open-cravat", "runtime", "Result created at", "Gene mapper", "primary_transcript"]})



def consequence():
    d = pd.read_csv(RES / "data_summary_consequence.csv")
    order = ["MIS", "SYN", "INT", "MLO", "STG", "SPL", "UT3", "UT5", "none"]
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule", " & \\multicolumn{2}{c}{all labelled variants} & \\multicolumn{2}{c}{10k subsample} \\\\",
             "Consequence & benign & pathogenic & benign & pathogenic \\\\", "\\midrule"]
    def get(data, cls, so):
        x = d[(d.data == data) & (d["class"] == cls) & (d.so == so)]["n"]
        return int(x.sum())
    tot = {k: 0 for k in ["an", "ap", "sn", "sp"]}
    for so in order:
        row = [get("all labelled", "neg", so), get("all labelled", "pos", so), get("subsample", "neg", so), get("subsample", "pos", so)]
        lines.append(f"{so} & " + " & ".join(f"{v:,}" for v in row) + " \\\\")
    shown = set(order)
    rest = d[~d.so.isin(shown)]
    rr = [int(rest[(rest.data == "all labelled") & (rest["class"] == "neg")].n.sum()), int(rest[(rest.data == "all labelled") & (rest["class"] == "pos")].n.sum()),
          int(rest[(rest.data == "subsample") & (rest["class"] == "neg")].n.sum()), int(rest[(rest.data == "subsample") & (rest["class"] == "pos")].n.sum())]
    lines.append("other codes & " + " & ".join(f"{v:,}" for v in rr) + " \\\\")
    allc = [d[(d.data == "all labelled") & (d["class"] == "neg")].n.sum(), d[(d.data == "all labelled") & (d["class"] == "pos")].n.sum(),
            d[(d.data == "subsample") & (d["class"] == "neg")].n.sum(), d[(d.data == "subsample") & (d["class"] == "pos")].n.sum()]
    lines += ["\\midrule", "Total & " + " & ".join(f"{int(v):,}" for v in allc) + " \\\\", "\\bottomrule", "\\end{tabular}"]
    write("tab_consequence.tex", "\n".join(lines))


# ---------------------------------------------------------------- results tables
def ms(m, s, nd=2, scale=100):
    return f"{scale * m:.{nd}f} $\\pm$ {scale * s:.{nd}f}"


def pfmt(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def main_table():
    t = pd.read_csv(RES / "results_table_prelim.csv")
    n = pd.read_csv(RES / "nested_final_summary.csv").set_index("variant").loc["nested_final"]
    LAB = {"sp_svm_rbf_stages_2d": "SP-SVM, 3 stages, RBF final", "sp_svm_rbf_stages_2d_residual": "SP-SVM, 3 stages, RBF final, residual 2nd coordinate"}
    rows = [(LAB.get(r.method, r.label), str(r.dimension), r.balanced_accuracy_mean, r.balanced_accuracy_std, r.mcc_mean, r.mcc_std, r.roc_auc_mean, r.roc_auc_std,
             r.method.startswith("sp_svm")) for r in t.itertuples()]
    rows.append(("SP-SVM, 3 stages, logistic final (nested CV)", "2", n.balanced_accuracy_mean, n.balanced_accuracy_std, n.mcc_mean, n.mcc_std,
                 n.roc_auc_mean, n.roc_auc_std, True))
    rows.sort(key=lambda r: -r[2])
    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Method & Dim. & Balanced acc.\\ (\\%) & MCC & ROC-AUC \\\\", "\\midrule"]
    for lab, dim, b, bs, m, msd, a, asd, hi in rows:
        d = "29" if "all" in dim else dim
        name = esc(lab).replace("SP-SVM", "SP-SVM")
        cells = [name, d, ms(b, bs), f"{m:.3f} $\\pm$ {msd:.3f}", f"{a:.3f} $\\pm$ {asd:.3f}"]
        if hi:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_main.tex", "\n".join(lines))


def ranking_table():
    v = pd.read_csv(RES / "spsvm_variants_summary.csv").set_index("variant")
    n = pd.read_csv(RES / "nested_final_summary.csv").set_index("variant")
    rows = [("RBF-SVM, $C=1$ (baseline)", v.loc["control"], None, None, None),
            ("RBF-SVM, $C$ chosen by inner CV", v.loc["step1_final_rbf_tuned"], v.loc["step1_final_rbf_tuned"].diff_roc_auc_vs_control, v.loc["step1_final_rbf_tuned"].p_holm_roc_auc_vs_control, v.loc["step1_final_rbf_tuned"].diff_balanced_accuracy_vs_control),
            ("Logistic regression (fixed)", v.loc["step1_final_logreg"], v.loc["step1_final_logreg"].diff_roc_auc_vs_control, v.loc["step1_final_logreg"].p_holm_roc_auc_vs_control, v.loc["step1_final_logreg"].diff_balanced_accuracy_vs_control),
            ("Logistic regression (chosen inside each fold, nested CV)", n.loc["nested_final"], n.loc["nested_final"].diff_roc_auc_vs_fixed_rbf, n.loc["nested_final"].p_holm_roc_auc_vs_fixed_rbf, n.loc["nested_final"].diff_balanced_accuracy_vs_fixed_rbf)]
    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Final classifier on the same 2D map & Bal.\\ acc.\\ (\\%) & ROC-AUC & $\\Delta$AUC & Holm $p$ (AUC) \\\\", "\\midrule"]
    for name, r, d, p, db in rows:
        da = "---" if d is None else f"${d:+.3f}$"
        pp = "---" if p is None else pfmt(p)
        lines.append(f"{name} & {100 * r.balanced_accuracy_mean:.2f} & {r.roc_auc_mean:.4f} & {da} & {pp} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_ranking.tex", "\n".join(lines))
    print("ranking: logreg dBA %.4f p %.3f; nested dBA %.4f p %.3f" % (rows[2][4], v.loc["step1_final_logreg"].p_holm_balanced_accuracy_vs_control, rows[3][4], n.loc["nested_final"].p_holm_balanced_accuracy_vs_fixed_rbf))


def design_table():
    v = pd.read_csv(RES / "spsvm_variants_summary.csv").set_index("variant")
    s5 = pd.read_csv(RES / "spsvm_step5_summary.csv").set_index("variant")
    s6 = pd.read_csv(RES / "spsvm_step6_summary.csv").set_index("variant")

    def cell(d, p, nd=2, scale=100):
        sign = f"${scale * d:+.{nd}f}$"
        return sign + (f" ({pfmt(p)})" if p < 0.05 else "")

    def cr(c):
        return f"${c:.2f}$" if c < 0 else f"{c:.2f}"

    def row(name, dba, pba, dauc, pauc, corr):
        return f"{name} & {cell(dba, pba)} & {cell(dauc, pauc, 4, 1)} & {corr} \\\\"

    orders = [k for k in v.index if k.startswith("step4_order")]
    ob = v.loc[orders, "diff_balanced_accuracy_vs_control"]
    oa = v.loc[orders, "diff_roc_auc_vs_control"]
    oc = v.loc[orders, "coord_correlation_mean"]
    sig_o = [k.split("_")[-1] for k in orders if v.loc[k, "p_holm_roc_auc_vs_control"] < 0.05]
    lines = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Change (reference) & $\\Delta$ Bal.\\ acc.\\ (pts) & $\\Delta$ ROC-AUC & Corr. \\\\", "\\midrule"]
    r = v.loc["step3_stage_linear"]; lines.append(row("Linear stages, D1, 2nd axis repeats the score (RBF stages)", r.diff_balanced_accuracy_vs_control, r.p_holm_balanced_accuracy_vs_control, r.diff_roc_auc_vs_control, r.p_holm_roc_auc_vs_control, cr(r.coord_correlation_mean)))
    r = v.loc["step2_cross_fit_off"]; lines.append(row("Cross-fitting off, D2 (on)", r.diff_balanced_accuracy_vs_control, r.p_holm_balanced_accuracy_vs_control, r.diff_roc_auc_vs_control, r.p_holm_roc_auc_vs_control, cr(r.coord_correlation_mean)))
    r = s5.loc["step5_residual_rbf"]; lines.append(row("Residual 2nd coordinate, D4 (pilot coordinate)", r.diff_balanced_accuracy_vs_control, r.p_holm_balanced_accuracy_vs_control, r.diff_roc_auc_vs_control, r.p_holm_roc_auc_vs_control, cr(r.coord_correlation_mean)))
    lines.append(f"Five other group orders, D3 (C-A-P) & ${100 * ob.min():+.2f}$ to ${100 * ob.max():+.2f}$ & ${oa.min():+.4f}$ to ${oa.max():+.4f}$ & {oc.min():.2f}--{oc.max():.2f} \\\\")
    for k, nm in [("d3_logreg", "$d=3$, D6 (logistic final, $d=2$)"), ("d4_logreg", "$d=4$, D6 (logistic final, $d=2$)")]:
        r = s6.loc[k]; lines.append(row(nm, r.diff_balanced_accuracy_vs_d2, r.p_holm_balanced_accuracy_vs_d2, r.diff_roc_auc_vs_d2, r.p_holm_roc_auc_vs_d2, cr(r.mean_abs_coord_corr_mean)))
    r = s6.loc["d3_rbf"]; lines.append(row("$d=3$, D6 (RBF final, $d=2$)", r.diff_balanced_accuracy_vs_d2, r.p_holm_balanced_accuracy_vs_d2, r.diff_roc_auc_vs_d2, r.p_holm_roc_auc_vs_d2, cr(r.mean_abs_coord_corr_mean)))
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_design.tex", "\n".join(lines))
    print("orders with significantly lower/higher AUC:", sig_o)
    print(s5.round(4)[["balanced_accuracy_mean", "roc_auc_mean", "coord_correlation_mean", "diff_balanced_accuracy_vs_control", "p_holm_balanced_accuracy_vs_control", "diff_roc_auc_vs_control", "p_holm_roc_auc_vs_control"]].to_string())
    print(s6.round(4)[["variant"] if "variant" in s6.columns else ["balanced_accuracy_mean"]].head(0))


def classreport():
    c = pd.read_csv(RES / "classification_report_compare.csv")
    lines = ["\\begin{tabular}{@{}llcccr@{}}", "\\toprule", "Model & Class & Precision & Recall & F1 & Support \\\\", "\\midrule"]
    for m in c.model.unique():
        d = c[c.model == m]
        first = True
        for r in d.itertuples():
            name = f"\\textbf{{{esc(m)}}}" if first else ""
            first = False
            if r._2 == "accuracy":
                lines.append(f" & accuracy & & & {r.f1:.4f} & {int(r.support):,} \\\\")
            else:
                lines.append(f"{name} & {esc(r._2)} & {r.precision:.4f} & {r.recall:.4f} & {r.f1:.4f} & {int(r.support):,} \\\\")
        lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_classreport.tex", "\n".join(lines))
    print(c.round(4).to_string(index=False))


def timing():
    t = pd.read_csv(RES / "timing_benchmark.csv")
    lines = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Model & Fit (s) & Predict (s) & Fit time vs.\\ linear SVM \\\\", "\\midrule"]
    for r in t.itertuples():
        lines.append(f"{esc(r.model)} & {r.fit_s:.2f} & {r.predict_s:.3f} & {r.fit_vs_linear_svm:.0f}$\\times$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_timing.tex", "\n".join(lines))
    print(t[["model", "fit_s", "predict_s", "fit_vs_linear_svm", "python", "sklearn"]].round(3).to_string(index=False))


def wilcoxon_table():
    t = pd.read_csv(RES / "results_table_prelim.csv")
    ref = t[t.method == "sp_svm_rbf_stages_2d"].iloc[0]
    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Method (compared with SP-SVM, RBF final) & $\\Delta$ Bal.\\ acc.\\ (pts) & Holm $p$ & $\\Delta$ ROC-AUC & Holm $p$ \\\\", "\\midrule"]
    for r in t.sort_values("balanced_accuracy_mean", ascending=False).itertuples():
        if r.method == "sp_svm_rbf_stages_2d":
            continue
        lines.append(f"{esc(r.label)} & ${100 * r.diff_balanced_accuracy_vs_spsvm_pilot:+.2f}$ & {pfmt(r.p_holm_balanced_accuracy_vs_spsvm_pilot)} & ${r.diff_roc_auc_vs_spsvm_pilot:+.3f}$ & {pfmt(r.p_holm_roc_auc_vs_spsvm_pilot)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_wilcoxon.tex", "\n".join(lines))


def sensitivity():
    s = pd.read_csv(RES / "missense_only_summary.csv").set_index("method")
    b = pd.read_csv(RES / "baseline_prelim_summary.csv")
    b = b[(b.split == "gene_disjoint") & (b.feature_set == "all_three")].set_index("method")
    v = pd.read_csv(RES / "spsvm_variants_summary.csv").set_index("variant")
    orig = {"linear_svm": (b.loc["linear_svm"].balanced_accuracy_mean, b.loc["linear_svm"].roc_auc_mean),
            "logistic_regression": (b.loc["logistic_regression"].balanced_accuracy_mean, b.loc["logistic_regression"].roc_auc_mean),
            "rbf_svm": (b.loc["rbf_svm"].balanced_accuracy_mean, b.loc["rbf_svm"].roc_auc_mean),
            "sp_svm_rbf_final": (v.loc["control"].balanced_accuracy_mean, v.loc["control"].roc_auc_mean),
            "sp_svm_logistic_final": (v.loc["step1_final_logreg"].balanced_accuracy_mean, v.loc["step1_final_logreg"].roc_auc_mean)}
    names = {"linear_svm": "Linear SVM", "logistic_regression": "Logistic regression", "rbf_svm": "RBF-SVM", "sp_svm_rbf_final": "SP-SVM, RBF final", "sp_svm_logistic_final": "SP-SVM, logistic final"}
    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", " & \\multicolumn{2}{c}{original subsample} & \\multicolumn{2}{c}{missense only} \\\\", "Method & Bal.\\ acc.\\ (\\%) & ROC-AUC & Bal.\\ acc.\\ (\\%) & ROC-AUC \\\\", "\\midrule"]
    for k, nm in names.items():
        ob, oa = orig[k]
        r = s.loc[k]
        lines.append(f"{nm} & {100 * ob:.2f} & {oa:.3f} & {100 * r.balanced_accuracy_mean:.2f} $\\pm$ {100 * r.balanced_accuracy_std:.2f} & {r.roc_auc_mean:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_sensitivity.tex", "\n".join(lines))
    print(s.round(4).to_string())


def fulldata_table():
    f = pd.read_csv(RES / "full_data_summary.csv").set_index("method")
    b = pd.read_csv(RES / "results_table_prelim.csv").set_index("method")
    names = [("logistic_regression", "Logistic regression", "logistic_regression"), ("linear_svm", "Linear SVM", "linear_svm"),
             ("gaussian_nb", "Gaussian naive Bayes", "gaussian_nb"), ("logistic_regression_balanced", "Logistic regression, balanced class weights", None),
             ("linear_svm_balanced", "Linear SVM, balanced class weights", None)]
    lines = ["\\begin{tabular}{@{}lccccccc@{}}", "\\toprule", " & \\multicolumn{3}{c}{all 208,827 labelled variants} & \\multicolumn{3}{c}{10k balanced subsample} & \\\\",
             "Method & Bal.\\ acc.\\ (\\%) & MCC & ROC-AUC & Bal.\\ acc.\\ (\\%) & MCC & ROC-AUC & Fit (s) \\\\", "\\midrule"]
    for k, nm, bk in names:
        r = f.loc[k]
        if bk:
            o = b.loc[bk]
            right = f"{100 * o.balanced_accuracy_mean:.2f} & {o.mcc_mean:.3f} & {o.roc_auc_mean:.3f}"
        else:
            right = "--- & --- & ---"
        lines.append(f"{nm} & {ms(r.balanced_accuracy_mean, r.balanced_accuracy_std)} & {r.mcc_mean:.3f} & {r.roc_auc_mean:.3f} & {right} & {r.fit_s_mean:.1f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_fulldata.tex", "\n".join(lines))
    print(f[["balanced_accuracy_mean", "mcc_mean", "roc_auc_mean", "fit_s_mean"]].round(4).to_string())


def scale_table():
    s = pd.read_csv(RES / "scale30k_summary.csv").set_index("method")
    tm = pd.read_csv(RES / "timing_benchmark.csv").set_index("model")
    t10 = {"linear_svm": tm.loc["Linear SVM (29 feat.)"].fit_s, "logistic_regression": tm.loc["Logistic regression (29 feat.)"].fit_s, "rbf_svm": tm.loc["RBF-SVM (29 feat.)"].fit_s,
           "sp_svm_rbf_final": tm.loc["SP-SVM, RBF final"].fit_s, "sp_svm_logistic_final": tm.loc["SP-SVM, logistic final"].fit_s}
    names = [("rbf_svm", "RBF-SVM, all features"), ("logistic_regression", "Logistic regression, all features"), ("linear_svm", "Linear SVM, all features"),
             ("sp_svm_rbf_final", "SP-SVM, RBF final"), ("sp_svm_logistic_final", "SP-SVM, logistic final")]
    lines = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule", "Method & Bal.\\ acc.\\ (\\%) & MCC & ROC-AUC & Fit (s) & Fit at 8k (s) & Growth \\\\", "\\midrule"]
    for k, nm in names:
        r = s.loc[k]
        lines.append(f"{nm} & {ms(r.balanced_accuracy_mean, r.balanced_accuracy_std)} & {r.mcc_mean:.3f} & {r.roc_auc_mean:.3f} & {r.fit_s_mean:.1f} & {t10[k]:.2f} & {r.fit_s_mean / t10[k]:.0f}$\\times$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_scale30k.tex", "\n".join(lines))
    cols = [c for c in s.columns if c.startswith("diff_") or c.startswith("p_holm")]
    print(s[["balanced_accuracy_mean", "balanced_accuracy_std", "mcc_mean", "roc_auc_mean", "fit_s_mean"] + cols].round(4).to_string())


def _sv(name):
    return pd.read_csv(RES / name)


def remaining_tables():
    import re
    pv = lambda p: pfmt(p)
    # ---- pilot
    txt = (RES / "pilot_original_output.txt").read_text()
    orig = {}
    cur = None
    for line in txt.splitlines():
        m = re.match(r"^==\s*(.*)$", line)
        if m and not m.group(1).startswith("spsvm"):
            cur = "WDBC" if "WDBC" in m.group(1) else ("Synthetic" if "Synthetic" in m.group(1) else None)
            continue
        m = re.match(r"^\s*(.+?)\s+(\d+\.\d+) ± (\d+\.\d+)\s*$", line)
        if m and cur:
            orig[(cur, m.group(1).strip())] = (float(m.group(2)), float(m.group(3)))
    p = _sv("pilot_reproduction_summary.csv")
    rows = [("Linear SVM, all features", "Linear SVM, all features"), ("RBF SVM, all features", "RBF SVM, all features"), ("PCA-2 + RBF SVM", "PCA-2 + RBF SVM"),
            ("PLS-2 + RBF SVM", "PLS-2 + RBF SVM"), ("SP-SVM, linear stages, 2D", ("Sequential SVM, 2D, 10 feats/stage", "SP-SVM (refactored), linear stages, 2D")),
            ("SP-SVM, kernel stages, 2D", ("Kernel sequential, 2D", "SP-SVM (refactored), kernel stages, 2D"))]
    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", " & \\multicolumn{2}{c}{WDBC (30 features)} & \\multicolumn{2}{c}{Synthetic (150 features)} \\\\", "Method & pilot script & refactored & pilot script & refactored \\\\", "\\midrule"]
    for nm, key in rows:
        ok, rk = (key, key) if isinstance(key, str) else key
        cells = []
        for ds, dsl in (("WDBC", "WDBC (30 feats)"), ("Synthetic", "Synthetic (150 feats)")):
            o = orig.get((ds, ok))
            r = p[(p.dataset == dsl) & (p.method == rk)]
            cells += [f"{o[0]:.2f} $\\pm$ {o[1]:.2f}" if o else "---", f"{100 * r['mean'].iloc[0]:.2f} $\\pm$ {100 * r['std'].iloc[0]:.2f}"]
        lines.append(f"{nm} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_pilot.tex", "\n".join(lines))
    # ---- leakage
    r = _sv("random_split_summary.csv").set_index("variant")
    b = _sv("baseline_prelim_summary.csv"); b = b[(b.split == "gene_disjoint") & (b.feature_set == "all_three")].set_index("method")
    v = _sv("spsvm_variants_summary.csv").set_index("variant")
    gd = {"linear_svm": (b.loc["linear_svm"].balanced_accuracy_mean, b.loc["linear_svm"].roc_auc_mean), "logistic_regression": (b.loc["logistic_regression"].balanced_accuracy_mean, b.loc["logistic_regression"].roc_auc_mean),
          "rbf_svm": (b.loc["rbf_svm"].balanced_accuracy_mean, b.loc["rbf_svm"].roc_auc_mean), "sp_svm_rbf_final": (v.loc["control"].balanced_accuracy_mean, v.loc["control"].roc_auc_mean),
          "sp_svm_logistic_final": (v.loc["step1_final_logreg"].balanced_accuracy_mean, v.loc["step1_final_logreg"].roc_auc_mean)}
    nm = {"linear_svm": "Linear SVM", "logistic_regression": "Logistic regression", "rbf_svm": "RBF-SVM", "sp_svm_rbf_final": "SP-SVM, RBF final", "sp_svm_logistic_final": "SP-SVM, logistic final"}
    lines = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule", " & \\multicolumn{3}{c}{Balanced accuracy (\\%)} & \\multicolumn{2}{c}{ROC-AUC} \\\\", "Method & gene-disjoint & random split & difference & gene-disjoint & random split \\\\", "\\midrule"]
    for k, n in nm.items():
        lines.append(f"{n} & {100 * gd[k][0]:.2f} & {100 * r.loc[k].balanced_accuracy_mean:.2f} & ${100 * (r.loc[k].balanced_accuracy_mean - gd[k][0]):+.2f}$ & {gd[k][1]:.4f} & {r.loc[k].roc_auc_mean:.4f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_leakage.tex", "\n".join(lines))
    # ---- calibration
    c = _sv("calibration_summary.csv").set_index("method")
    nm = {"logistic_regression": "Logistic regression", "linear_svm_platt": "Linear SVM + Platt scaling", "rbf_svm_platt": "RBF-SVM + Platt scaling", "sp_svm_logistic_final": "SP-SVM, logistic final"}
    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Method & Brier score & Log loss & ECE & ROC-AUC \\\\", "\\midrule"]
    for k, n in nm.items():
        x = c.loc[k]
        lines.append(f"{n} & {x.brier_mean:.4f} $\\pm$ {x.brier_std:.4f} & {x.log_loss_mean:.4f} & {x.ece_mean:.4f} & {x.roc_auc_mean:.4f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_calibration.tex", "\n".join(lines))
    # ---- SVM-RFE
    f = _sv("svm_rfe_summary.csv").set_index("variant")
    lines = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Method & Bal.\\ acc.\\ (\\%) & MCC & ROC-AUC \\\\", "\\midrule"]
    for k in [2, 3, 10, 20]:
        x = f.loc[f"svm_rfe_{k}_features"]
        lines.append(f"SVM-RFE to {k} features + RBF-SVM & {ms(x.balanced_accuracy_mean, x.balanced_accuracy_std)} & {x.mcc_mean:.3f} & {x.roc_auc_mean:.3f} \\\\")
    x = v.loc["step1_final_logreg"]
    lines.append(f"SP-SVM, logistic final (2D map, for comparison) & {100 * x.balanced_accuracy_mean:.2f} $\\pm$ {100 * x.balanced_accuracy_std:.2f} & {x.mcc_mean:.3f} & {x.roc_auc_mean:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_rfe.tex", "\n".join(lines))

    def diffcell(s, k, metric, nd):
        d = s.loc[k][f"diff_{metric}_vs_ref"]; p = s.loc[k][f"p_holm_{metric}_vs_ref"]
        scale = 100 if metric == "balanced_accuracy" else 1
        return f"${scale * d:+.{nd}f}$" + (f" ({pv(p)})" if p < 0.05 else "")

    # ---- orth
    o = _sv("orth_summary.csv").set_index("variant")
    nm = [("orth_rbf_stages_rbf_final", "RBF stages, orthogonal 2nd coordinate, RBF final", "RBF final (control)"), ("orth_rbf_stages_logistic_final", "RBF stages, orthogonal 2nd coordinate, logistic final", "logistic final"),
          ("linear_stages_orth_rbf_final", "Linear stages, orthogonal 2nd coordinate, RBF final", "RBF final (control)"), ("linear_stages_orth_logistic_final", "Linear stages, orthogonal 2nd coordinate, logistic final", "logistic final")]
    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Variant & Bal.\\ acc.\\ (\\%) & $\\Delta$ Bal.\\ acc.\\ (pts) & $\\Delta$ ROC-AUC & Corr. \\\\", "\\midrule"]
    for k, n, ref in nm:
        x = o.loc[k]
        lines.append(f"{n} & {100 * x.balanced_accuracy_mean:.2f} & {diffcell(o, k, 'balanced_accuracy', 2)} & {diffcell(o, k, 'roc_auc', 4)} & {x.coord_correlation_mean:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_orth.tex", "\n".join(lines))
    # ---- indicator / skip
    i = _sv("indicator_summary.csv").set_index("variant")
    nm = [("sp_logistic_no_indicator", "SP-SVM, logistic final, no missing indicators"), ("sp_logistic_skip_missing_group", "SP-SVM, logistic final, skip a stage if its whole group is missing"),
          ("sp_logistic_skip_no_indicator", "SP-SVM, skip, and no missing indicators"), ("logistic_regression_no_indicator", "Logistic regression, no missing indicators"), ("rbf_svm_no_indicator", "RBF-SVM, no missing indicators")]
    lines = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Variant (against the same method with indicators) & Bal.\\ acc.\\ (\\%) & $\\Delta$ Bal.\\ acc.\\ (pts) & $\\Delta$ ROC-AUC \\\\", "\\midrule"]
    for k, n in nm:
        x = i.loc[k]
        lines.append(f"{n} & {100 * x.balanced_accuracy_mean:.2f} & {diffcell(i, k, 'balanced_accuracy', 2)} & {diffcell(i, k, 'roc_auc', 4)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_indicator.tex", "\n".join(lines))
    # ---- stage partition
    sz = _sv("stagesize_summary.csv").set_index("variant")
    pn = _sv("partition_nested_summary.csv").set_index("variant").loc["nested_partition_logistic_final"]
    rb = _sv("results_table_prelim.csv").set_index("method").loc["rbf_svm"]
    nm = [("1_stage_all_29", "1 stage (C+A+P)"), ("2_stages_CA_P", "2 stages (C+A | P)"), ("2_stages_C_AP", "2 stages (C | A+P)"),
          ("3_stages_C_A_P", "3 stages (C | A | P), reference"), ("6_stages_halves", "6 stages (each group halved)")]
    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Stage partition (logistic final) & Bal.\\ acc.\\ (\\%) & ROC-AUC & $\\Delta$ Bal.\\ acc.\\ (pts) & $\\Delta$ ROC-AUC \\\\", "\\midrule"]
    for k, n in nm:
        x = sz.loc[k]
        dd = ("---", "---") if k == "3_stages_C_A_P" else (diffcell(sz, k, "balanced_accuracy", 2), diffcell(sz, k, "roc_auc", 4))
        lines.append(f"{n} & {100 * x.balanced_accuracy_mean:.2f} & {x.roc_auc_mean:.4f} & {dd[0]} & {dd[1]} \\\\")
    dba, dauc = pn.diff_balanced_accuracy_vs_ref, pn.diff_roc_auc_vs_ref
    lines.append("\\midrule")
    lines.append(f"\\textbf{{Partition chosen in each fold (nested CV)}} & \\textbf{{{100 * pn.balanced_accuracy_mean:.2f}}} & \\textbf{{{pn.roc_auc_mean:.4f}}} & ${100 * dba:+.2f}$ ({pv(pn.p_holm_balanced_accuracy_vs_ref)}) & ${dauc:+.4f}$ ({pv(pn.p_holm_roc_auc_vs_ref)}) \\\\")
    lines.append(f"RBF-SVM, all 29 features (comparison) & {100 * rb.balanced_accuracy_mean:.2f} & {rb.roc_auc_mean:.4f} & & \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_partition.tex", "\n".join(lines))
    # ---- tuned
    tu = _sv("tuned_summary.csv").set_index("variant")
    nm = [("logistic_regression_tuned", "Logistic regression, $C$ tuned", "logistic_regression"), ("linear_svm_tuned", "Linear SVM, $C$ tuned", "linear_svm"),
          ("rbf_svm_tuned", "RBF-SVM, $C$ and $\\gamma$ tuned", "rbf_svm"), ("sp_svm_logistic_final_tuned_C", "SP-SVM (logistic final), stage $C$ tuned", None)]
    base = {"logistic_regression": ("logistic_regression", ), "linear_svm": ("linear_svm", ), "rbf_svm": ("rbf_svm", )}
    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Method (tuned by nested CV) & Bal.\\ acc.\\ (\\%) & ROC-AUC & $\\Delta$ Bal.\\ acc.\\ (pts) & $\\Delta$ ROC-AUC \\\\", "\\midrule"]
    for k, n, _ in nm:
        x = tu.loc[k]
        lines.append(f"{n} & {ms(x.balanced_accuracy_mean, x.balanced_accuracy_std)} & {x.roc_auc_mean:.4f} & {diffcell(tu, k, 'balanced_accuracy', 2)} & {diffcell(tu, k, 'roc_auc', 4)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_tuned.tex", "\n".join(lines))
    # print quick facts for the text
    g = _sv("greedy_order_summary.csv").iloc[0]
    print("greedy:", round(100 * g.balanced_accuracy_mean, 2), round(g.roc_auc_mean, 4), round(100 * g.diff_balanced_accuracy_vs_ref, 2), round(g.p_holm_balanced_accuracy_vs_ref, 3))


def robustness_table():
    def pr(f, a, b, metric):
        x = f[f.variant == a].set_index(["repeat", "fold"]).sort_index()[metric]
        y = f[f.variant == b].set_index(["repeat", "fold"]).sort_index()[metric]
        from scipy.stats import wilcoxon
        return float((x - y).mean()), float(wilcoxon(x, y).pvalue)

    def cell(d, p, nd=2, scale=100):
        return f"${scale * d:+.{nd}f}$ ({pfmt(p)})" if p < 0.05 else f"${scale * d:+.{nd}f}$ (n.s.)"
    rows = []
    # main 10k (nested choice of the partition)
    pn = _sv("partition_nested_folds.csv"); pn["variant"] = "two"
    st = pd.read_csv(RES / "baseline_prelim_folds.csv"); st = st[(st.split == "gene_disjoint") & (st.feature_set == "all_three")]
    v = pd.read_csv(RES / "spsvm_variants_folds.csv")
    allf = pd.concat([pn[["variant", "repeat", "fold", "balanced_accuracy", "roc_auc"]], st[st.method == "rbf_svm"].assign(variant="rbf")[["variant", "repeat", "fold", "balanced_accuracy", "roc_auc"]],
                      v[v.variant == "step1_final_logreg"].assign(variant="three")[["variant", "repeat", "fold", "balanced_accuracy", "roc_auc"]]])
    m = lambda n: allf[allf.variant == n].balanced_accuracy.mean()
    rows.append(("Main 10k subsample (seed 0)", "nested choice", 100 * m("rbf"), 100 * m("three"), 100 * m("two"), pr(allf, "two", "rbf", "balanced_accuracy"), pr(allf, "two", "three", "balanced_accuracy"), pr(allf, "two", "rbf", "roc_auc")))
    for sd, lab in [(11, "Fresh 10k draw 1 (seed 11)"), (12, "Fresh 10k draw 2 (seed 12)"), (13, "Fresh 10k draw 3 (seed 13)")]:
        f = _sv(f"robust_seed{sd}_folds.csv")
        mm = lambda n: f[f.variant == n].balanced_accuracy.mean()
        rows.append((lab, "nested choice", 100 * mm("rbf_svm"), 100 * mm("3_stages_C_A_P"), 100 * mm("nested_partition_choice"), pr(f, "nested_partition_choice", "rbf_svm", "balanced_accuracy"),
                     pr(f, "nested_partition_choice", "3_stages_C_A_P", "balanced_accuracy"), pr(f, "nested_partition_choice", "rbf_svm", "roc_auc")))
    f = _sv("robust_scale30k_folds.csv")
    mm = lambda n: f[f.variant == n].balanced_accuracy.mean()
    rows.append(("30k subsample", "fixed (C $|$ A+P)", 100 * mm("rbf_svm"), 100 * mm("sp_svm_logistic_final"), 100 * mm("2_stages_C_AP"), pr(f, "2_stages_C_AP", "rbf_svm", "balanced_accuracy"),
                 pr(f, "2_stages_C_AP", "sp_svm_logistic_final", "balanced_accuracy"), pr(f, "2_stages_C_AP", "rbf_svm", "roc_auc")))
    lines = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule", "Data & Two-stage design & RBF-SVM & 3 stages & 2 stages & $\\Delta$ vs RBF-SVM & $\\Delta$ vs 3 stages \\\\", "\\midrule"]
    for lab, kind, rb, th, tw, a, b, auc in rows:
        lines.append(f"{lab} & {kind} & {rb:.2f} & {th:.2f} & {tw:.2f} & {cell(a[0], a[1])} & {cell(b[0], b[1])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_robust.tex", "\n".join(lines))
    for r in rows:
        print(r[0], "AUC dvs rbf %.4f p %.4f" % (r[7][0], r[7][1]))

if __name__ == "__main__":
    which = sys.argv[1:] or ["static"]
    if "static" in which:
        features(); group_missing(); labels(); manifest(); modules(); consequence()
    if "results" in which:
        main_table(); ranking_table(); design_table(); classreport(); timing(); wilcoxon_table()
    if "remaining" in which:
        remaining_tables()
    if "robust" in which:
        robustness_table()
    if "wilcoxon" in which:
        wilcoxon_table()
    if "fulldata" in which:
        fulldata_table()
    if "scale" in which:
        scale_table()
    if "sensitivity" in which:
        sensitivity()
