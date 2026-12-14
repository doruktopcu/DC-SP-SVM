# Wide feature set without predictor scores (Step 15, 23 Nov 2026)

Script: `scripts/build_wide_features.py`. Per-column record: `results/wide_feature_catalogue.csv` (feature, group, tier, source column, transform, coverage, positives, kept, priority, membership of the 100/200/300 sets). Data: `data/clinvar_base_data_s/wide_v1.csv.gz`, the 199,011 clean variants of Step 13 (first row per input line, joined by `base__original_line`, `base__uid` checked).

## Rule

A column is a feature only if it is a **measurement** (allele frequencies, counts and coverage of population cohorts), a **per-site statistic of a multiple alignment** that is not trained on any labels and is not a pathogenicity predictor (phyloP, phastCons, GERP, SiPhy), a **curated annotation** (UniProt/Swiss-Prot protein features, InterPro domain presence, ENCODE/Ensembl/GeneHancer regulatory element types, RepeatMasker class, GTEx eQTL presence), or a **deterministic property of the change** (amino-acid and nucleotide identity, the Step 13 substitution properties, codon position, exon number, amino-acid position, chromosome X).

A column is **never** a feature if it is the output of another predictor (any supervised or unsupervised score of pathogenicity, deleteriousness, function or splicing, with its rank, class or prediction), a knowledge base of variant interpretations or literature (risk of label leakage), an identifier or free text, or too rare (coverage below 1%, or a binary column with fewer than 50 positive variants among the 199,011).

The rule is about what a column *is*, not about how well it predicts: no label was used to choose a feature.

## Excluded families

| Reason | Families (OpenCRAVAT annotators) |
|---|---|
| Predictor output (pathogenicity, deleteriousness, functional or splicing score; ranks, classes and predictions included) | sift, polyphen2, provean, mutation_assessor, lrt, alphamissense, esm1b, eve, primateai, cadd, cadd_exome, dann, dann_coding, fathmm_mkl, fathmm_xf, fathmm_xf_coding, mutpred1, mutpred2, mutationtaster, vest, revel, metasvm, metalr, metarnn, bayesdel, clinpred, varity_r, chasmplus (and its 33 cancer types), cscape, cscape_coding, ditto, gmvp, mistic, phdsnpg, fitcons, genocanyon, linsight, ncer, funseq2, ccr (regression residuals), segway (segmentation model), spliceai, dbscsnv, cardioboost, aloft, genehancer score |
| Knowledge base of interpretations or literature | clinvar, clinvar_acmg, omim, civic, cancer_genome_interpreter, pharmgkb, gwas_catalog, grasp, litvar_full, cancer hotspots, denovo, mitomap, cma (match to a database of known variants), cedar |
| Almost empty on the clean set | hgdp, abraom, regulomedb, vista_enhancer, mirbase, ncrna, javierre_promoters, brca1_func_assay, arrvars, swissprot lipidation (14 variants) and rare topology / repeat levels (12 one-hot levels in all) |
| Identifier or free text | transcript and protein identifiers, coordinates, UniProt accessions, PubMed ids, raw position ranges |

## Kept: 322 features in five families

| Family (SP-SVM domain group) | Tier 1 | Tier 2 | Tier 3 | All | Content |
|---|---|---|---|---|---|
| Conservation | 11 | 0 | 0 | 11 | phyloP and phastCons (100 vertebrates, 470 mammals, 17 primates), GERP NR and RS, SiPhy log-odds, SiPhy stationary frequency of the reference and the alternative base |
| Population frequency | 23 | 44 | 91 | 158 | per source (gnomAD v4, v3, v2, All of Us, Regeneron, ALFA, 1000 Genomes, ESP, UK10K): one "absent from this source" indicator; overall frequency; gnomAD v4 count, number of alleles and homozygotes (tier 1); frequency per population (tier 2); counts per population and the 26 1000 Genomes populations (tier 3) |
| Substitution | 22 | 48 | 0 | 70 | the 19 substitution properties of Step 13 and the codon position (tier 1); one-hot wild-type and mutant amino acid, reference and alternative base (tier 2) |
| Protein annotation | 30 | 30 | 0 | 60 | in a Swiss-Prot / UniProt / InterPro domain, transmembrane, intramembrane, repeat, motif, peptide, binding sites (active site, calcium, DNA, metal, nucleotide, zinc finger), crosslink, disulfide bond, glycosylation, propeptide, signal and transit peptide, topology (9 levels) (tier 1); the 30 most frequent Swiss-Prot domain names (tier 2; chosen by frequency, not label) |
| Regulatory and genomic context | 15 | 8 | 0 | 23 | ENCODE cCRE class (5) and bound, Ensembl regulatory build region (6), GeneHancer element type (3) (tier 1); RepeatMasker class (4), GTEx eQTL, chromosome X, exon number, amino-acid position (tier 2) |
| **Total** | **101** | **130** | **91** | **322** | |

**Sets of 100, 200 and 300.** The features are put in one priority order (tier, then family in the order of the table, then the order above) and the sets are its first 100, 200 and 300 features, so the sets are nested. Composition: 100 = conservation 11, population 23, substitution 22, protein annotation 30, context 14; 200 = 11, 67, 70, 37, 15; 300 = 11, 136, 70, 60, 23.

## Transforms and missing values

Frequencies `log10(AF + 1e-6)`; counts `log1p`; nothing fitted. One indicator per population source (all of its columns missing) is a feature; the remaining missing values are median-imputed inside the training fold (`scripts/run_wide.py`). Fraction of missing cells in the 300-feature matrix of the main subsample: 23%.

## Caveat that no rule removes

ClinVar submitters classify variants with the ACMG/AMP criteria, which use population frequency (BA1, BS1, PM2) and computational and conservation evidence (PP3, BP4). Population frequency and conservation are therefore part of how many labels were made. This is the same caveat as for the 29-feature benchmark (final report, threats to validity); it affects absolute accuracies, not comparisons between methods on the same features and folds.
