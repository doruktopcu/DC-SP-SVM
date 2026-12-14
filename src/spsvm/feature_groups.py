"""Feature groups for the ClinVar + OpenCRAVAT data (columns of processed_features_v2).

Order matters for SP-SVM: groups are folded into the 2D map one at a time.
Only groups in SAFE_GROUPS are used as features. The protein-level predictors
were split by the circularity audit (results/feature_audit.md).
"""

GROUPS = {
    # Evolutionary conservation scores. Rank copies (*_r, *_rank) are left out.
    "conservation": [
        "gerp__gerp_nr",
        "gerp__gerp_rs",
        "phastcons__phastcons100_vert",
        "phastcons__phastcons470_mamm",
        "phastcons__phastcons17way_primate",
        "phylop__phylop100_vert",
        "phylop__phylop470_mamm",
        "phylop__phylop17_primate",
        "siphy__logodds",
    ],
    # Population allele frequency: one overall frequency per source, plus gnomAD v4 homozygotes.
    "allele_frequency": [
        "gnomad4__af",
        "gnomad3__af",
        "gnomad__af",
        "allofus250k__gvs_all_af",
        "allofus250k__gvs_max_af",
        "regeneron__ALL_AF",
        "alfa__total_freq",
        "thousandgenomes__af",
        "esp6500__ea_pop_af",
        "esp6500__aa_pop_af",
        "uk10k_cohort__uk10k_af",
        "gnomad4__nhomalt",
    ],
    # Protein-level predictors that passed the circularity audit (results/feature_audit.md, tier A).
    "protein_predictors": [
        "sift__score",
        "provean__score",
        "mutation_assessor__score",
        "lrt__lrt_score",
        "eve__score",
        "esm1b__score",
        "primateai__primateai_score",
        "alphamissense__am_pathogenicity",
    ],
    # Audit tier B: other disease-label supervision or indirect dependence. Sensitivity analysis only.
    "protein_predictors_tier_b": [
        "metasvm__score",
        "metalr__score",
        "polyphen2__hdiv_rank",
        "cadd__phred",
    ],
    # Audit tier C: trained on ClinVar or HGMD labels. Never used as features.
    "protein_predictors_removed": [
        "revel__score",
        "vest__score",
        "bayesdel__bayesdel_noAF_score",
        "clinpred__score",
        "metarnn__score",
        "varity_r__varity_r",
    ],
    # Splicing scores. Very sparse for missense variants.
    "splicing": [
        "spliceai__ds_ag",
        "spliceai__ds_al",
        "spliceai__ds_dg",
        "spliceai__ds_dl",
        "dbscsnv__ada_score",
        "dbscsnv__rf_score",
    ],
    # Protein domain annotations (text; used for missingness only so far).
    "domain": [
        "swissprot_domains__domain",
        "uniprot_domain__domain",
        "interpro__domain",
    ],
}

SAFE_GROUPS = ["conservation", "allele_frequency", "protein_predictors"]

# Allele frequencies are heavy-tailed near zero: use log10(af + AF_EPS).
LOG_AF_COLUMNS = [c for c in GROUPS["allele_frequency"] if c != "gnomad4__nhomalt"]
AF_EPS = 1e-6
# Homozygote counts: log1p.
LOG1P_COLUMNS = ["gnomad4__nhomalt"]

ID_COLUMNS = ["base__uid", "base__original_line", "base__hugo", "y"]


def columns(groups):
    """All columns of the named groups, in group order."""
    return [c for g in groups for c in GROUPS[g]]
