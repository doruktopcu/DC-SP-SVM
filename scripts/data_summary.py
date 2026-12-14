"""Descriptive tables for the report's data section (reads data/, writes results/data_summary_*.csv).

1. label x review-status breakdown of the 209,640 annotated variants (ClinVar download, linked rows);
2. funnel counts from the raw ClinVar download to the 10k subsample;
3. per-feature table for the 29 model features: OpenCRAVAT module version, transform, missing share per
   class in the 10k subsample and in all labelled variants, class medians after the transform;
4. gene structure of the subsample (rows per gene, genes with both classes, share of the largest genes).
Nothing is modified; originals are read only.
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spsvm.feature_groups import AF_EPS, GROUPS, LOG1P_COLUMNS, LOG_AF_COLUMNS, SAFE_GROUPS  # noqa: E402

D = ROOT / "data" / "clinvar_base_data_s"
RES = ROOT / "results"


def versions():
    con = sqlite3.connect(f"file:{D / 'opencravat_input.txt.sqlite'}?mode=ro&immutable=1", uri=True)
    info = dict(con.execute("select * from info").fetchall())
    return dict(x.split(":") for x in info["_annotators"].split(","))


def transformed(df, col):
    v = pd.to_numeric(df[col], errors="coerce")
    if col in LOG_AF_COLUMNS:
        return np.log10(v + AF_EPS)
    if col in LOG1P_COLUMNS:
        return np.log1p(v)
    return v


def main():
    ann = pd.read_csv(D / "annotated_with_clinvar_labels.csv", low_memory=False)
    lab = ann.groupby(["Germline classification", "Germline review status"]).size().rename("n").reset_index()
    lab.to_csv(RES / "data_summary_labels.csv", index=False)
    print("annotated rows", len(ann), "genes", ann["base__hugo"].nunique())
    print(ann["Germline classification"].value_counts().to_string())
    print(ann["Germline review status"].value_counts().to_string())

    ext = pd.read_csv(D / "extract_groups.csv.gz", low_memory=False)
    sub = pd.read_csv(D / "subsample_10k_seed0.csv.gz", low_memory=False)
    ext = ext[ext["y"].notna()].copy()
    print("labelled", len(ext), "with gene", ext["base__hugo"].notna().sum())

    ver = versions()
    rows = []
    for g in SAFE_GROUPS:
        for c in GROUPS[g]:
            module = c.split("__")[0]
            t = "log10(x + 1e-6)" if c in LOG_AF_COLUMNS else ("log1p(x)" if c in LOG1P_COLUMNS else "none")
            r = {"group": g, "column": c, "module": module, "module_version": ver.get(module, "?"), "transform": t}
            for name, d in [("sub", sub), ("all", ext)]:
                miss = pd.to_numeric(d[c], errors="coerce").isna()
                r[f"{name}_missing_pos"] = miss[d["y"] == 1].mean()
                r[f"{name}_missing_neg"] = miss[d["y"] == 0].mean()
            s = transformed(sub, c)
            r["median_pos"] = s[sub["y"] == 1].median()
            r["median_neg"] = s[sub["y"] == 0].median()
            rows.append(r)
    feat = pd.DataFrame(rows)
    feat.round(4).to_csv(RES / "data_summary_features.csv", index=False)
    print(feat.round(3).to_string(index=False))

    grp = []
    for g in SAFE_GROUPS:
        for name, d in [("sub", sub), ("all", ext)]:
            allmiss = pd.DataFrame({c: pd.to_numeric(d[c], errors="coerce").isna() for c in GROUPS[g]}).all(axis=1)
            grp.append({"group": g, "data": name, "all_missing_pos": allmiss[d["y"] == 1].mean(), "all_missing_neg": allmiss[d["y"] == 0].mean()})
    grp = pd.DataFrame(grp)
    grp.round(4).to_csv(RES / "data_summary_group_missing.csv", index=False)
    print(grp.round(4).to_string(index=False))

    per = sub.groupby("base__hugo")["y"].agg(["size", "mean"])
    both = ((per["mean"] > 0) & (per["mean"] < 1)).sum()
    top = per["size"].sort_values(ascending=False)
    gene = {"genes": len(per), "median_rows_per_gene": float(per["size"].median()), "mean_rows_per_gene": float(per["size"].mean()),
            "max_rows_per_gene": int(per["size"].max()), "genes_with_one_row": int((per["size"] == 1).sum()),
            "genes_with_both_classes": int(both), "genes_pos_only": int((per["mean"] == 1).sum()), "genes_neg_only": int((per["mean"] == 0).sum()),
            "share_rows_top10_genes": float(top.head(10).sum() / len(sub)), "share_rows_top50_genes": float(top.head(50).sum() / len(sub))}
    pd.Series(gene).to_csv(RES / "data_summary_genes.csv", header=["value"])
    print(gene)
    print(top.head(10).to_string())
    # label detail of the subsample, joined via base__uid is ambiguous (28 repeats): use original line
    ann_u = ann.drop_duplicates("base__original_line")  # 28 repeated rows share an input line; none are in the subsample
    j = sub.merge(ann_u[["base__original_line", "Germline classification", "Germline review status"]], on="base__original_line", how="left", validate="one_to_one")
    print(pd.crosstab(j["Germline classification"], j["y"]).to_string())
    print(j["Germline review status"].value_counts().to_string())
    pd.crosstab(j["Germline classification"], j["y"]).to_csv(RES / "data_summary_subsample_labels.csv")

    # consequence on OpenCRAVAT's primary (MANE) transcript vs ClinVar's "missense" filter (any transcript)
    so = ann.drop_duplicates("base__original_line")[["base__original_line", "base__so"]]
    lab_all = ext.merge(so, on="base__original_line", how="left")
    lab_sub = sub.merge(so, on="base__original_line", how="left", validate="one_to_one")
    rows = []
    for name, d in [("all labelled", lab_all), ("subsample", lab_sub)]:
        d = d.assign(so=d["base__so"].fillna("none"))
        for cls, lbl in [(1, "pos"), (0, "neg")]:
            vc = d[d["y"] == cls]["so"].value_counts()
            for k, v in vc.items():
                rows.append({"data": name, "class": lbl, "so": k, "n": int(v)})
    so_tab = pd.DataFrame(rows)
    so_tab.to_csv(RES / "data_summary_consequence.csv", index=False)
    for name in ["all labelled", "subsample"]:
        t = so_tab[so_tab.data == name].pivot(index="so", columns="class", values="n").fillna(0).astype(int)
        t["total"] = t.sum(axis=1)
        print(name); print(t.sort_values("total", ascending=False).head(8).to_string())
        n_mis = int(t.loc["MIS", "total"]) if "MIS" in t.index else 0
        print("share MIS:", round(n_mis / t["total"].sum(), 4), " pos non-MIS:", int(t["pos"].sum() - t.loc["MIS", "pos"]), " neg non-MIS:", int(t["neg"].sum() - t.loc["MIS", "neg"]))


if __name__ == "__main__":
    main()
