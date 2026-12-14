# Circularity audit of protein-level predictors (14 Nov 2026)

Rule (CLAUDE.md Section 3): remove any predictor whose training labels came from ClinVar or HGMD.

Evidence: abstracts retrieved from PubMed for all 17 papers, plus the methods sections of 10 papers read on PMC / Europe PMC. "Abstract" in the evidence column means only the abstract was read. Each row gives the DOI.

## Tier C: trained on ClinVar or HGMD labels → removed

| Predictor (column) | Training labels | Evidence | Paper |
|---|---|---|---|
| REVEL (`revel__score`) | Positives: HGMD disease missense mutations. Negatives: rare neutral exome variants. ClinVar used only for testing. | Methods, "Training Variants" | [10.1016/j.ajhg.2016.08.016](https://doi.org/10.1016/j.ajhg.2016.08.016) |
| VEST (`vest__score`) | About 45,000 HGMD disease mutations against common ESP variants. | Abstract | [10.1186/1471-2164-14-S3-S3](https://doi.org/10.1186/1471-2164-14-S3-S3) |
| BayesDel (`bayesdel__bayesdel_noAF_score`) | Positives: ClinVar P/LP plus UniProtKB disease variants. | Methods, "BayesDel" | [10.1002/humu.23158](https://doi.org/10.1002/humu.23158) |
| ClinPred (`clinpred__score`) | ClinVar P/LP against ClinVar B/LB. | Abstract and Methods, "Training Dataset" | [10.1016/j.ajhg.2018.08.005](https://doi.org/10.1016/j.ajhg.2018.08.005) |
| MetaRNN (`metarnn__score`) | ClinVar P/LP against ClinVar B/LB. Inputs also include VEST4 and REVEL. | Methods, "Training sets" | [10.1186/s13073-022-01120-z](https://doi.org/10.1186/s13073-022-01120-z) |
| VARITY (`varity_r__varity_r`) | Core set: ClinVar P/LP and B/LB. Add-on positives include HGMD. | Methods, "Core and add-on training sets" | [10.1016/j.ajhg.2021.08.012](https://doi.org/10.1016/j.ajhg.2021.08.012) |

## Tier B: no ClinVar/HGMD by name, but supervised on other disease labels or indirectly dependent → excluded from the main analysis (conservative choice)

The rule does not strictly cover these. They are held out because UniProt disease annotations overlap ClinVar. They can be added back in a sensitivity analysis.

| Predictor (column) | Training labels | Evidence | Paper |
|---|---|---|---|
| MetaSVM, MetaLR (`metasvm__score`, `metalr__score`) | UniProt deleterious (Mendelian disease) against UniProt neutral variants. ClinVar not used; HGMD not mentioned. | Results, "Curation of training and testing datasets" | [10.1093/hmg/ddu733](https://doi.org/10.1093/hmg/ddu733) |
| PolyPhen-2 (`polyphen2__hdiv_rank`) | UniProt damaging / disease-causing alleles against assumed non-damaging differences. ClinVar and HGMD not mentioned; Supplementary Methods not read. | Main text | [10.1038/nmeth0410-248](https://doi.org/10.1038/nmeth0410-248) |
| CADD (`cadd__phred`) | Fixed human-derived alleles against simulated variants; no disease labels. Indirect: PolyPhen and SIFT are among its input features. | Abstract; main text | [10.1038/ng.2892](https://doi.org/10.1038/ng.2892) |

## Tier A: no disease-label training found → kept (group `protein_predictors`)

| Predictor (column) | Basis | Evidence | Paper |
|---|---|---|---|
| SIFT (`sift__score`) | Sequence-homology conservation. | Abstract | [10.1093/nar/gkg509](https://doi.org/10.1093/nar/gkg509) |
| PROVEAN (`provean__score`) | Alignment-based score; UniProt variants used to evaluate it. | Abstract | [10.1371/journal.pone.0046688](https://doi.org/10.1371/journal.pone.0046688) |
| MutationAssessor (`mutation_assessor__score`) | Evolutionary conservation patterns; disease variants used to evaluate it. | Abstract | [10.1093/nar/gkr407](https://doi.org/10.1093/nar/gkr407) |
| LRT (`lrt__lrt_score`) | Likelihood ratio test on 32 vertebrate species. | Abstract | [10.1101/gr.092619.109](https://doi.org/10.1101/gr.092619.109) |
| EVE (`eve__score`) | Unsupervised generative model of sequence variation across organisms; no labels. | Abstract | [10.1038/s41586-021-04043-8](https://doi.org/10.1038/s41586-021-04043-8) |
| ESM1b (`esm1b__score`) | Pretrained protein language model, not trained on ClinVar/HGMD. Caveat: ClinVar and HGMD benchmarks informed the choice of model and of the long-sequence method. | Methods (full text) | [10.1038/s41588-023-01465-0](https://doi.org/10.1038/s41588-023-01465-0) |
| PrimateAI (`primateai__primateai_score`) | Common human and primate variants against unlabelled variants. ClinVar used for evaluation only. | Abstract; Results | [10.1038/s41588-018-0167-z](https://doi.org/10.1038/s41588-018-0167-z) |
| AlphaMissense (`alphamissense__am_pathogenicity`) | Fine-tuned on human and primate population frequency data; the abstract says it is not explicitly trained on clinical benchmarks. Caveat: full text not read, so how the class thresholds were set is unverified. Only the continuous score is used, not `am_class`. | Abstract | [10.1126/science.adg7492](https://doi.org/10.1126/science.adg7492) |

## Limits of this audit

- For SIFT, PROVEAN, MutationAssessor, LRT, EVE and AlphaMissense only the abstract was read. The two caveats in Tier A (ESM1b selection, AlphaMissense thresholds) are a mild form of dependence on ClinVar and should be stated in the report.
- OpenCRAVAT may ship newer versions than the cited papers (e.g. VEST 4.5.2). Version-specific training data was not checked.
- M-CAP is named in the brief but is not among the annotators in this dataset.
- Other predictor families in the table (MutPred, FATHMM, MutationTaster, DANN, PhD-SNPg, MISTIC, gMVP, DITTO, CHASMplus and others) are not audited and not used.
- Tier A scores are still not independent of the labels in a broader sense: ClinVar submitters use some of these tools as evidence when classifying variants. No feature filter removes that.
