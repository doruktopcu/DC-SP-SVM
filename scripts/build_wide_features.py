"""Wide feature table without predictor scores (Step 15). python scripts/build_wide_features.py

Why: the 29 features of the final benchmark include eight protein predictors, i.e. outputs of other models. This table collects
every *meaningful* annotation of the OpenCRAVAT result that is a measurement, a curated annotation or a deterministic property of
the substitution, and none that is the output of another predictor. It is the input of scripts/run_wide.py (100, 200 and 300
features; domain, automatic and hybrid groups).

Rules (documented per column in results/wide_feature_catalogue.csv, per family in results/wide_feature_audit.md):
  kept     measured allele frequencies, counts and coverage (population cohorts); per-site conservation statistics of multiple
           alignments (phyloP, phastCons, GERP, SiPhy; not trained on any labels and not pathogenicity predictors); curated UniProt
           protein annotations; ENCODE / Ensembl / GeneHancer regulatory element types; RepeatMasker class; GTEx eQTL presence;
           properties of the amino-acid and nucleotide change (Step 13 substitution features, amino-acid and nucleotide identity,
           codon position); position in the transcript (exon number, amino-acid position); chromosome X.
  excluded every pathogenicity, deleteriousness or functional predictor score and its rank, class or prediction (SIFT, PolyPhen-2,
           PROVEAN, MutationAssessor, LRT, AlphaMissense, ESM1b, EVE, PrimateAI, CADD, DANN, FATHMM, MutPred, MutationTaster, VEST,
           REVEL, MetaSVM/LR/RNN, BayesDel, ClinPred, VARITY, CHASMplus, CScape, DITTO, gMVP, MISTIC, PHD-SNPg, fitCons, GenoCanyon,
           LINSIGHT, ncER, FunSeq2, CCR, Segway, SpliceAI, dbscSNV, CardioBoost, ALoFT, GeneHancer score); every knowledge base
           of variant interpretations or literature (ClinVar, ACMG, OMIM, CIViC, OncoKB, PharmGKB, GWAS catalog, LitVar, cancer
           hotspots, CGI, denovo-db, MITOMAP, CMA, CEDAR, GRASP); identifiers and free text; columns with < 1% coverage or binary
           columns with < 50 positive variants among the 199,011 clean variants.
Transforms (row by row, nothing fitted): frequencies log10(AF + 1e-6); counts log1p; one missing indicator per population source
(all of its columns missing). Remaining missing values are imputed inside the training fold by run_wide.py.

Priority tiers (fixed by the rules above, no label used): tier 1 = the features of every family that summarise it (overall
frequency per source, conservation, substitution properties, protein-annotation flags, regulatory element types); tier 2 = finer
detail (frequencies per population, amino-acid and nucleotide identity, protein domain names, transcript position); tier 3 = raw
counts and the finest population splits. The sets of 100, 200 and 300 features are the first 100, 200 and 300 of this priority
order (tier, then family, then the order written below), so the sets are nested.

Inputs (unchanged): processed_features_v2.csv.gz (first row per input line, as Step 13), clean_v2.csv.gz.
Outputs: data/clinvar_base_data_s/wide_v1.csv.gz (199,011 rows), results/wide_feature_catalogue.csv.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D, RES = ROOT / "data" / "clinvar_base_data_s", ROOT / "results"
MIN_COVER, MIN_POS = 0.01, 50
AA3 = ["Ala", "Arg", "Asn", "Asp", "Cys", "Gln", "Glu", "Gly", "His", "Ile", "Leu", "Lys", "Met", "Phe", "Pro", "Ser", "Thr", "Trp", "Tyr", "Val"]

# ---------------------------------------------------------------- population frequency sources: (source, AF columns, count columns)
GNOMAD4_POPS = ["afr", "ami", "amr", "asj", "eas", "fin", "mid", "nfe", "sas", "rem"]
ALLOFUS_POPS = ["afr", "amr", "eas", "eur", "mid", "oth", "sas"]
KG_SUB = {"thousandgenomes_ad_mixed_american": ["clm", "mxl", "pel", "pur"], "thousandgenomes_african": ["asw", "acb", "esn", "gwd", "lwk", "msl", "yri"],
          "thousandgenomes_east_asian": ["cdx", "chb", "jpt", "khv", "chs"], "thousandgenomes_european": ["gbr", "ibs", "fin", "tsi", "ceu"],
          "thousandgenomes_south_asian": ["beb", "gih", "itu", "pjl", "stu"]}
SOURCES = {  # source -> columns used for "all missing"
    "gnomad4": ["gnomad4__af"], "gnomad": ["gnomad__af"], "gnomad3": ["gnomad3__af"], "allofus250k": ["allofus250k__gvs_all_af"],
    "regeneron": ["regeneron__ALL_AF"], "alfa": ["alfa__total_freq"], "thousandgenomes": ["thousandgenomes__af"],
    "esp6500": ["esp6500__ea_pop_af", "esp6500__aa_pop_af"], "uk10k": ["uk10k_cohort__uk10k_af"]}

# (column, transform, tier): "f" = log10(x + 1e-6), "c" = log1p(x)
A_TIER1 = [("gnomad4__af", "f"), ("gnomad__af", "f"), ("gnomad3__af", "f"), ("allofus250k__gvs_all_af", "f"), ("allofus250k__gvs_max_af", "f"),
           ("regeneron__ALL_AF", "f"), ("alfa__total_freq", "f"), ("thousandgenomes__af", "f"), ("esp6500__ea_pop_af", "f"),
           ("esp6500__aa_pop_af", "f"), ("uk10k_cohort__uk10k_af", "f"), ("gnomad4__ac", "c"), ("gnomad4__an", "c"), ("gnomad4__nhomalt", "c")]
A_TIER2 = ([(f"gnomad4__af_{p}", "f") for p in GNOMAD4_POPS] + [(f"gnomad__af_{p}", "f") for p in ["afr", "amr", "asj", "eas", "fin", "nfe", "oth", "sas"]]
           + [(f"gnomad3__af_{p}", "f") for p in ["afr", "asj", "eas", "fin", "lat", "nfe", "oth", "sas"]]
           + [(f"allofus250k__gvs_{p}_af", "f") for p in ALLOFUS_POPS]
           + [(f"thousandgenomes__{p}_af", "f") for p in ["afr", "amr", "eas", "eur", "sas"]]
           + [("alfa_european__european_freq", "f"), ("alfa_latin_american__latin1_freq", "f"), ("alfa_latin_american__latin2_freq", "f"),
              ("alfa_other__other_freq", "f"), ("uk10k_cohort__uk10k_twins_af", "f"), ("uk10k_cohort__uk10k_alspac_af", "f")])
A_TIER3 = ([(f"gnomad4__{k}_{p}", "c") for p in GNOMAD4_POPS for k in ("ac", "an", "nhomalt")]
           + [(f"allofus250k__gvs_{p}_{k}", "c") for p in ["all", "max"] + ALLOFUS_POPS for k in ("ac", "an")]
           + [("regeneron__ALL_AC", "c"), ("regeneron__ALL_AN", "c"), ("alfa__total_alt", "c"), ("alfa_european__european_alt", "c"),
              ("alfa_latin_american__latin1_alt", "c"), ("alfa_latin_american__latin2_alt", "c"), ("alfa_other__other_alt", "c"),
              ("uk10k_cohort__uk10k_ac", "c"), ("uk10k_cohort__uk10k_twins_ac", "c"), ("uk10k_cohort__uk10k_alspac_ac", "c")]
           + [(f"{fam}__{p}_af", "f") for fam, ps in KG_SUB.items() for p in ps])
C_COLS = ["phylop__phylop100_vert", "phylop__phylop470_mamm", "phylop__phylop17_primate", "phastcons__phastcons100_vert",
          "phastcons__phastcons470_mamm", "phastcons__phastcons17way_primate", "gerp__gerp_nr", "gerp__gerp_rs", "siphy__logodds"]
SUB_COLS = ["sub_blosum62", "sub_grantham", "sub_hyd_wt", "sub_hyd_mut", "sub_d_hyd", "sub_vol_wt", "sub_vol_mut", "sub_d_vol", "sub_charge_wt",
            "sub_charge_mut", "sub_pol_wt", "sub_pol_mut", "sub_d_pol", "sub_mut_pro", "sub_wt_gly", "sub_wt_pro", "sub_wt_cys", "sub_mut_cys", "sub_transition"]
CAT_COLS = ["base__chrom", "base__exonno", "base__cchange", "swissprot_domains__domain", "swissprot_domains__topo", "swissprot_domains__transmem",
            "swissprot_domains__repeat", "swissprot_domains__intramem", "swissprot_domains__motif", "swissprot_domains__peptide",
            "swissprot_binding__act", "swissprot_binding__ca", "swissprot_binding__dna", "swissprot_binding__metal", "swissprot_binding__np",
            "swissprot_binding__zn", "swissprot_binding__uniprotkb", "swissprot_ptm__crosslnk", "swissprot_ptm__disulfid", "swissprot_ptm__carbohyd",
            "swissprot_ptm__lipid", "swissprot_ptm__propep", "swissprot_ptm__signal", "swissprot_ptm__transit", "uniprot_domain__domain",
            "interpro__domain", "ccre_screen___group", "ccre_screen__bound", "ensembl_regulatory_build__region", "genehancer__feature_name",
            "repeat__repeatclass", "gtex__gtex_gene", "siphy__pi", "allofus250k__gvs_max_subpop"]
FLAGS_U = [("swissprot_domains__domain", "in_domain_swissprot"), ("uniprot_domain__domain", "in_domain_uniprot"), ("interpro__domain", "in_domain_interpro"),
           ("swissprot_domains__transmem", "transmembrane"), ("swissprot_domains__intramem", "intramembrane"), ("swissprot_domains__repeat", "in_repeat"),
           ("swissprot_domains__motif", "in_motif"), ("swissprot_domains__peptide", "in_peptide"), ("swissprot_binding__uniprotkb", "binding_any"),
           ("swissprot_binding__act", "active_site"), ("swissprot_binding__ca", "calcium_binding"), ("swissprot_binding__dna", "dna_binding"),
           ("swissprot_binding__metal", "metal_binding"), ("swissprot_binding__np", "nucleotide_binding"), ("swissprot_binding__zn", "zinc_finger"),
           ("swissprot_ptm__crosslnk", "crosslink"), ("swissprot_ptm__disulfid", "disulfide_bond"), ("swissprot_ptm__carbohyd", "glycosylation"),
           ("swissprot_ptm__lipid", "lipidation"), ("swissprot_ptm__propep", "propeptide"), ("swissprot_ptm__signal", "signal_peptide"),
           ("swissprot_ptm__transit", "transit_peptide")]


def load():
    num = sorted({c for c, _ in A_TIER1 + A_TIER2 + A_TIER3} | set(C_COLS))
    pf = pd.read_csv(D / "processed_features_v2.csv.gz", usecols=["base__uid", "base__original_line"] + num + CAT_COLS, low_memory=False)
    pf = pf[~pf.base__original_line.duplicated()]  # first row per input line, as in Step 13 (R2)
    cl = pd.read_csv(D / "clean_v2.csv.gz", usecols=["base__uid", "base__original_line", "base__hugo", "label", "base__achange",
                                                     "base__ref_base", "base__alt_base"] + SUB_COLS, low_memory=False)
    m = cl.merge(pf, on="base__original_line", how="left", validate="1:1", suffixes=("", "_pf"))
    assert (m.base__uid == m.base__uid_pf).all()
    return m.drop(columns="base__uid_pf")


def build(m):
    feats, cat = {}, []

    def add(name, values, group, tier, source, transform, note=""):
        v = pd.Series(values, index=m.index, dtype=float)
        binary = set(np.unique(v.dropna())) <= {0.0, 1.0}
        cover, pos = float(v.notna().mean()), int((v == 1).sum()) if binary else None
        keep = cover >= MIN_COVER and (not binary or pos >= MIN_POS) and v.nunique() > 1
        cat.append({"feature": name, "group": group, "tier": tier, "source_column": source, "transform": transform, "coverage": round(cover, 4),
                    "positives": pos, "kept": keep, "note": note if keep else (note + "; " if note else "") + "dropped: too rare or constant"})
        if keep:
            feats[name] = v

    # conservation
    for c in C_COLS:
        add(c, pd.to_numeric(m[c], errors="coerce"), "conservation", 1, c, "none")
    pi = m["siphy__pi"].astype(str).str.split(";", expand=True).apply(pd.to_numeric, errors="coerce")
    base_ix = {"A": 0, "C": 1, "G": 2, "T": 3}
    for which, col in (("ref", "base__ref_base"), ("alt", "base__alt_base")):
        ix = m[col].map(base_ix)
        vals = np.array([pi.iat[i, int(j)] if pd.notna(j) and pi.shape[1] == 4 else np.nan for i, j in enumerate(ix)])
        add(f"siphy_pi_{which}", vals, "conservation", 1, "siphy__pi", f"stationary frequency of the {which} base at the site")
    # population frequency
    for src, cols in SOURCES.items():
        add(f"miss_{src}", m[cols].isna().all(axis=1).astype(float), "population", 1, ",".join(cols), "indicator: not in this source")
    for tier, lst in ((1, A_TIER1), (2, A_TIER2), (3, A_TIER3)):
        for c, t in lst:
            x = pd.to_numeric(m[c], errors="coerce")
            add(c, np.log10(x + 1e-6) if t == "f" else np.log1p(x), "population", tier, c, "log10(x+1e-6)" if t == "f" else "log1p")
    for lev in sorted(m["allofus250k__gvs_max_subpop"].dropna().unique()):
        add(f"allofus_max_subpop_{lev}", (m["allofus250k__gvs_max_subpop"] == lev).astype(float).where(m["allofus250k__gvs_max_subpop"].notna()),
            "population", 3, "allofus250k__gvs_max_subpop", "one-hot", "population with the highest All of Us frequency")
    # substitution
    for c in SUB_COLS:
        add(c, m[c], "substitution", 1, c, "none", "Step 13 substitution feature")
    cpos = pd.to_numeric(m["base__cchange"].str.extract(r"^c\.(\d+)[ACGT]>[ACGT]$")[0], errors="coerce")
    for k in (1, 2, 3):
        add(f"codon_pos_{k}", ((cpos - 1) % 3 + 1 == k).astype(float).where(cpos.notna()), "substitution", 1, "base__cchange", "one-hot")
    ach = m["base__achange"].str.extract(r"^p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$")
    for aa in AA3:
        add(f"wt_{aa}", (ach[0] == aa).astype(float), "substitution", 2, "base__achange", "one-hot")
    for aa in AA3:
        add(f"mut_{aa}", (ach[2] == aa).astype(float), "substitution", 2, "base__achange", "one-hot")
    for b in "ACGT":
        add(f"ref_{b}", (m.base__ref_base == b).astype(float), "substitution", 2, "base__ref_base", "one-hot")
    for b in "ACGT":
        add(f"alt_{b}", (m.base__alt_base == b).astype(float), "substitution", 2, "base__alt_base", "one-hot")
    # protein annotation (UniProt / Swiss-Prot, InterPro)
    for col, name in FLAGS_U:
        add(name, m[col].notna().astype(float), "protein_annotation", 1, col, "present")
    topo = m["swissprot_domains__topo"]
    for lev in topo.value_counts().index:
        add(f"topo_{re.sub(r'[^a-z]+', '_', lev.lower()).strip('_')}", (topo == lev).astype(float), "protein_annotation", 1, "swissprot_domains__topo", "one-hot")
    names = m["swissprot_domains__domain"].dropna().str.split(";").explode().str.strip()
    top = names.value_counts().head(30).index
    for nm in top:
        hit = m["swissprot_domains__domain"].fillna("").str.split(";").apply(lambda xs: nm in [x.strip() for x in xs])
        add(f"domain_{re.sub(r'[^a-z0-9]+', '_', nm.lower()).strip('_')}", hit.astype(float), "protein_annotation", 2, "swissprot_domains__domain",
            "multi-hot (30 most frequent Swiss-Prot domain names; frequency only, no label)")
    # regulatory and genomic context
    for col, prefix, tier in (("ccre_screen___group", "ccre", 1), ("ensembl_regulatory_build__region", "regbuild", 1),
                              ("genehancer__feature_name", "genehancer", 1), ("repeat__repeatclass", "repeat", 2)):
        for lev in m[col].value_counts().index:
            add(f"{prefix}_{re.sub(r'[^a-z0-9]+', '_', str(lev).lower()).strip('_')}", (m[col] == lev).astype(float), "regulatory_context", tier, col, "one-hot")
    add("ccre_bound", (m["ccre_screen__bound"] == "Yes").astype(float), "regulatory_context", 1, "ccre_screen__bound", "present")
    add("gtex_eqtl", m["gtex__gtex_gene"].notna().astype(float), "regulatory_context", 2, "gtex__gtex_gene", "present (variant is a GTEx eQTL)")
    add("chrX", (m.base__chrom == "chrX").astype(float), "regulatory_context", 2, "base__chrom", "X-linked")
    add("exon_number", np.log1p(pd.to_numeric(m.base__exonno, errors="coerce")), "regulatory_context", 2, "base__exonno", "log1p")
    add("aa_position", np.log10(pd.to_numeric(ach[1], errors="coerce")), "regulatory_context", 2, "base__achange", "log10")
    return pd.DataFrame(feats), pd.DataFrame(cat)


GROUP_ORDER = ["conservation", "population", "substitution", "protein_annotation", "regulatory_context"]


def main():
    m = load()
    F, cat = build(m)
    kept = cat[cat.kept].copy()
    kept["g"] = kept.group.map(GROUP_ORDER.index)
    kept = kept.reset_index().sort_values(["tier", "g", "index"]).drop(columns=["g", "index"])
    kept["priority"] = np.arange(1, len(kept) + 1)
    cat = cat.merge(kept[["feature", "priority"]], on="feature", how="left")
    for k in (100, 200, 300):
        cat[f"in_{k}"] = cat.priority <= k
    cat.to_csv(RES / "wide_feature_catalogue.csv", index=False)
    out = pd.concat([m[["base__uid", "base__original_line", "base__hugo", "label"]], F[kept.feature.tolist()]], axis=1)
    out.to_csv(D / "wide_v1.csv.gz", index=False)
    print("rows", len(out), "kept features", len(kept), "dropped", int((~cat.kept).sum()))
    print(cat[cat.kept].groupby(["tier", "group"]).size().unstack(fill_value=0))
    for k in (100, 200, 300):
        print(k, cat[cat[f"in_{k}"]].groupby("group").size().to_dict())


if __name__ == "__main__":
    main()
