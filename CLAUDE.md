# CLAUDE.md: SP-SVM for Genetic Variant Classification (CMP730 course project)

This is the project brief for a coding agent working in this folder. Read it fully before writing code.

This repository (github.com/doruktopcu/DC-SP-SVM, public) is a clean copy, made on 14 Dec 2026, of the project's development repository. It does not carry that repository's history: commit IDs (e.g. `35dd44a`, `6923165`, `2896a19`) and the tags `v1.0` and `v1.1` named in dated entries below, and the `git_commit` column of the results files, refer to the development history. They are kept as a record of what was run.

## 1. Context
- **Course:** CMP730 Pattern Classification, Hacettepe University, Fall 2026 (instructor: Assoc. Prof. Dr. Cemil Zalluhoğlu).
- **Student:** Doruk Topcu (doruktopcu@hacettepe.edu.tr, N25142281). Individual project.
- **Proposal:** submitted 22 Oct 2026, at `docs/proposal_submitted/` (1 page). A longer 5-page draft with the full protocol and pilot table is at `docs/proposal_5page_reference/`. Use it as the detailed spec.
- **Project Drive folder** (all deliverables also go here): https://drive.google.com/drive/folders/1tLO-3SB9OpoZida_4JlWoTKE0ua-ZDeW
- **Course scope:** classical pattern recognition. **No deep-learning training.** LLMs are *not* the focus. At most, an optional small exploratory experiment with a local LLM at the very end, clearly labelled as such.

### Deadlines
| Date | Deliverable |
|---|---|
| 19 Nov 2026 | Progress presentation |
| 26 Nov 2026 | Progress report |
| 17 Dec 2026 (chosen by Doruk; 24 Dec was the other slot) | Final presentation |
| End of term | Final report, in the course elsarticle template (`docs/report_template/`) |

Grading: proposal + progress 15%, project presentation 20%, final report 20%.

## 2. The method: Sequential Projection SVM (SP-SVM)
**Goal:** classify missense variants as pathogenic vs. benign while showing the decision in a **2D (or 3D) space**, built one feature group at a time.

1. Split the features into ordered groups `B_1 … B_T`, e.g. conservation, population frequency, protein/structural, and other annotation families.
2. Let `z_0` be empty. At stage `t`, form `a_t = [z_{t-1}, x_{B_t}]`, standardise it, and set
   `z_t = ( f_t(a_t), w_t^T a_t ) ∈ R^d`, with `d = 2` by default, where:
   - `f_t` = the decision function of an SVM trained on `a_t` (linear or RBF);
   - `w_t` = a further linear-SVM direction, orthogonal to the earlier ones (more if `d > 2`).
3. A final SVM `g` classifies `z_T`. Platt-calibrate `g` (`CalibratedClassifierCV`) for probabilities.
4. **Cross-fitting:** during training, each stage's outputs passed to the next stage must be **out-of-fold** (`cross_val_predict`), so later stages never see in-sample scores. At test time, use stage models refit on the full training fold.

### Design choices to study (the "improvement" part of the project)
- **D1:** linear vs. RBF stages.
- **D2:** cross-fitting on/off. Expect "off" to overfit.
- **D3:** feature-group order: domain order vs. random vs. greedy (add next the group that most improves inner-CV score).
- **D4:** an informative second coordinate. In the pilot, coordinate 2 was strongly correlated with the stage score (see `figures` from `pilot/make_figure.py`). Try orthogonalising it against `f_t`, or using the top direction of the residual after projecting out `f_t`. Report the correlation between the coordinates.
- **D5:** missing groups. If a variant lacks a whole annotation group, skip that stage (`z_t = z_{t-1}`) rather than imputing. Compare against imputation and missing-indicator baselines.
- **D6:** `d = 2` vs. `d = 3`, and stage size.

### Pilot results (reproduce these first, as a sanity check)
Run from `pilot/`: `python spsvm_pilot.py` and `python spsvm_pilot_kernel.py`. Setup: 10 stratified 70/30 splits, balanced accuracy, stages of 10 features, `d = 2`.

| Method | WDBC (30 feats) | Synthetic (150 feats) |
|---|---|---|
| Linear SVM, all features | 96.61 ± 1.32 | 68.15 ± 1.75 |
| RBF SVM, all features | 97.00 ± 1.01 | 79.28 ± 1.29 |
| PCA-2 + RBF SVM | 91.96 ± 2.44 | 61.09 ± 1.24 |
| PLS-2 + RBF SVM | 95.88 ± 1.56 | 69.53 ± 1.93 |
| SP-SVM, linear stages, 2D | 96.94 ± 0.92 | 68.35 ± 1.93 |
| SP-SVM, kernel stages, 2D | 96.91 ± 1.10 | 75.37 ± 1.33 |

The synthetic set comes from `make_classification(n_samples=1500, n_features=150, n_informative=20, n_redundant=30, n_clusters_per_class=3, class_sep=1.0, flip_y=0.02, random_state=0)`.

**Main technical goal:** close the gap between kernel-stage SP-SVM and the full RBF-SVM (75.4 vs. 79.3) without growing the representation beyond 2–3 dimensions.

## 3. Data (ClinVar + OpenCRAVAT)
- Doruk's own ClinVar missense collection annotated with OpenCRAVAT goes in `data/` (git-ignored). **Inspect it first** and fill in "Dataset facts" below.
- **Labels:**
  - **Positive:** Pathogenic + Likely pathogenic.
  - **Negative:** Benign + Likely benign.
  - Use review status ≥ 1 star. Drop conflicting interpretations from training.
- **VUS** are never used for training. After training, project them onto the learned 2D map (an analysis figure, not an evaluation).
- **Circularity (important):** remove any predictor whose training labels came from ClinVar or HGMD. Verify each tool's training data from its paper; do not guess. Candidates to check first: ClinPred, MetaSVM, MetaLR, M-CAP, REVEL, VEST4, BayesDel. List what you removed and why in `results/feature_audit.md`.
- **Balance and size:** use a balanced subsample that is manageable for kernel SVMs (start around 10–20k variants and scale if runtime allows; RBF-SVM training is roughly quadratic in n). Record the exact counts.
- **Feature groups:** derive them from the OpenCRAVAT annotator families (conservation, allele frequency, protein/structure, splicing/other). Keep the grouping in one config file (`src/spsvm/feature_groups.yaml` or `.py`).

### Dataset facts (inspected; script `scripts/inspect_clinvar.py`, outputs in `results/dataset_counts.csv` and `results/dataset_missingness.csv`)
- **Current dataset (new export, supersedes the 63k file below):** ClinVar germline missense SNVs, ≥1 star, Benign/LB/P/LP (`data/clinvar_base_data_s/`, see `EXTRACTION.md`). OpenCRAVAT 3.2.3, hg38, 184 annotators, job 261022-225420, output `opencravat_input.txt.sqlite`. 209,640 annotated rows, all matched to the download by line number. Labels from the download: 62,320 P/LP, 147,301 B/LB, 19 "Likely risk allele" unlabelled. OpenCRAVAT's own ClinVar label agrees with the download on all 208,201 rows where both are P/B. 28 coordinate duplicates still to decide on. Counts from `scripts/link_opencravat_labels.py`.
- **Old file (63k, kept for reference):** `data/full_cravat_v3_63k.csv` (824 MB, 63,463 rows, 777 columns: OpenCRAVAT v3 output with `base__*`, `clinvar__*` and about 150 annotator families). Also `data/clinvar_result_full_context_from_clinvar.txt` (ClinVar export, TSV, 63,490 data rows, overlapping but not identical to the OpenCRAVAT rows; not yet reconciled) and `data/clin_var_ids.txt` (VCV IDs).
- **Funnel:** 63,463 raw → 63,453 after removing 10 exact duplicate rows → 60,968 missense (`base__so == MIS`) → 60,961 labelled (7 "Conflicting classifications" dropped) → 22,715 P/LP (positive) and 38,246 B/LB (negative). 7,207 genes.
- **Rows (total / P+LP / B+LB / VUS):** 60,961 / 22,715 / 38,246 / **0**. The export has no "Uncertain significance" rows, so the VUS projection needs a separate VUS source (not yet in `data/`).
- **Review status:** every labelled row has ≥1 star (56,439 "multiple submitters, no conflicts", 4,485 "expert panel", 8 "practice guideline", 1 "single submitter"). The star filter removes nothing here.
- **Label strings:** the `clinvar__sig` column contains combined labels such as "Pathogenic/Likely pathogenic", "Benign/Likely benign" and risk or penetrance qualifiers. Mapping: any "pathogenic" without "benign" → positive, any "benign" without "pathogenic" → negative, "Conflicting" → dropped.
- **Balanced subsample:** not drawn yet. The natural ratio is 37% positive. A 10k subsample at 5k per class fits the 10–20k target.
- **Leakage to exclude:** the `clinvar__*` and `clinvar_acmg__*` columns carry the label itself and are never features.
- **Columns used per group:** not fixed yet. It depends on the circularity audit. Candidate families by group, with coverage (fraction of labelled missense with any value, from `results/dataset_missingness.csv`):
  - *Conservation:* phylop 92.0%, phastcons 99.9%, gerp 99.9%, siphy 99.8%.
  - *Allele frequency:* gnomad 75.1%, gnomad3 71.1%, allofus250k 76.1%, alfa 71.3%, regeneron 80.4%, thousandgenomes 51.8%, esp6500 49.7%, gnomad4 11.2%.
  - *Protein / predictors:* alphamissense 98.0%, revel 98.2%, sift 97.2%, provean 97.8%, polyphen2 92.0%, esm1b 94.5%, cadd 100%, metarnn 100%, bayesdel 99.8%, metasvm 99.4%, metalr 99.4%, clinpred 99.4%, vest 97.7%. Predictors such as REVEL, MetaSVM, MetaLR, ClinPred, VEST and BayesDel must be checked for ClinVar/HGMD training before use.
  - *Domain / structure:* swissprot_domains 50.6%, uniprot_domain 36.7%, interpro 14.0%. No RSA or DSSP structure family is present.
  - *Splicing / other:* spliceai 5.7%, dbscsnv 3.1%, dann 73.9%, gwas_catalog 4.8%.
  - *Knowledge-base annotations (circularity check needed):* omim 41.1%, civic 0.2%, oncokb 0%, cancer_hotspots 0.8%, pharmgkb 0.2%, litvar_full 44.3%, clinvar_acmg 16.9%.
- **Missingness per group:** conservation is nearly complete. Allele frequency is the sparse group: gnomad4 is at 11%, and the 1000 Genomes and ESP families at about 50%. The main protein predictors are at 92–100%. Splicing is almost always missing. Domain features are partial. Whole-group missingness will be the test case for D5.

### Changes from the brief (after inspection)
- The export has no VUS rows. **Decision (22 Nov): VUS are not used and the VUS map is dropped (no ground truth).** Dataset date = download date 23.10.2026.
- The ≥1-star rule is a no-op on this export (all labelled rows qualify), kept for transparency.
- The file has 63k rows and 2,485 non-missense rows, so missense filtering is required.

- **Data audit of 20 Nov 2026 (new export):**
  - **Missense is not guaranteed.** ClinVar's "missense" filter matches any transcript. On OpenCRAVAT's primary (MANE) transcript only 95.0% of the 209,640 variants are `base__so == MIS`; the rest (SYN, INT, MLO, STG, SPL, UTR) are strongly class-skewed (e.g. 3,665 of 3,666 SYN are benign; 1,633 of 1,707 MLO are pathogenic). The experimental subsample contains 437 such variants (4.4%). A missense-only sensitivity analysis is in `results/missense_only_*.csv`; whether to restrict the data is an open decision.
  - **Review status.** The "every labelled row has at least one star" statement belonged to the old 63k file. In the new export 67.0% are single submitter (1 star), 30.5% multiple submitters, 2.4% expert panel, and 33 rows have "no assertion criteria provided" (0 stars). They were not removed.
  - **Repeats.** 53 annotated rows share an input line (25 variants appearing 2-3 times, 28 extra rows); none is in the 10k subsample.
  - **Versions.** `StratifiedGroupKFold` builds different folds in scikit-learn 1.6.0 and 1.8.0 (none of the 15 test folds coincide). Fold-by-fold comparisons need one environment. All reported results use Python 3.12.1 / scikit-learn 1.6.0 / NumPy 1.26.4 / pandas 2.2.3 (the framework Python at `/Library/Frameworks/Python.framework/Versions/3.12`). A first set of nested, step-5 and step-6 runs in 1.8.0 was repeated in 1.6.0.
  - **More data (21 Nov).** Linear models on all 208,827 labelled variants and all methods on a 30,000-variant balanced subsample (`scripts/run_full_data.py`, `results/full_data_*`, `results/scale30k_*`) give the same picture as the 10k runs; RBF-SVM and SP-SVM were not run on all variants (cost about n^2; a fit would take about 45 min).
  - **Remaining studies (21 Nov).** All studies of the brief were run (`scripts/run_remaining.py`, `REPORT.md`): leakage gap small (+0.06 to +0.21 points), calibration good, missing indicators worth about 1.4 points, nested tuning changes nothing, and **a two-stage SP-SVM (conservation | allele frequency + protein predictors), chosen by nested CV, matches the full RBF-SVM (94.50%)**. Confirmed on three fresh 10k draws and on 30k variants (`results/robust_*`, 22 Nov): equal to the RBF-SVM in accuracy, +0.3 to +0.6 over three stages, higher ROC-AUC. The first D1 result (linear stages collapse, corr 1.00) was an artefact of using the same direction twice; `second_coord="orth"` is the fair version.
  - **Module versions and checksums.** Versions are read from the `info` table of the OpenCRAVAT result (EXTRACTION.md was corrected: metasvm and metalr are 1.1.0); file checksums are in `results/data_manifest.csv`. The ClinVar release date shown on the website at download time was not recorded; by Doruk's recollection (23 Nov) it was most likely the 19 Oct 2026 release (not verified). OpenCRAVAT 3.2.3.
  - **Final benchmark (22 Nov).** Every number of the final report comes from one protocol on the clean standard: `scripts/run_final.py` + `scripts/summarise_final.py` → `results/final_*` (main subsample `clean_10k_seed0`, 15 gene-disjoint folds identical to `run_standard.py`; robustness on three disjoint 10k draws `clean_10k_seed{21,22,23}_disjoint` (Step 14) and `clean_30k_seed0`; linear models on all 199,011). **Main SP-SVM = 2 stages C | A+P, logistic final: 94.62% BA, ROC-AUC 0.988**, +0.21 over the RBF-SVM (Holm p = 0.017), level with LR/linear SVM, never below a baseline on the five data sets. A one-shot 2D linear-SVM projection with a logistic final is as accurate (94.49%): the sequential build adds the view, not accuracy. Missing indicators matter most (0.6–1.0 points); 3 stages −0.30, 6 stages −0.57; other D1–D6 choices within noise. SP-SVM fit 4.9 s on 8k (108× linear SVM). Do not compare these numbers fold by fold with the earlier (pre-cleaning) tables: different variants.
  - **Wide features and automatic groups (23 Nov, Step 15).** Asked by Doruk: 100/200/300 meaningful features that are not another model's output, plus automatic grouping. `scripts/build_wide_features.py` -> `wide_v1.csv.gz` (322 features: conservation 11, population 158, substitution 70, protein annotation 60, regulatory/context 23; rules and exclusions in `results/wide_feature_audit.md`). Estimator option `auto_group` (`src/spsvm/auto_groups.py`: rank/missingness similarity, spectral clustering for a fixed number, tree cut otherwise; fitted inside `fit`). `scripts/run_wide.py` + `summarise_wide.py` -> `results/wide_*` (same 15 folds as the final benchmark). Without predictors: LR 92.87%, RBF-SVM 92.34%, SP-SVM 2 automatic groups 93.05% (ROC-AUC 0.9789, best) with 300 features; every SP-SVM level with LR and above the RBF-SVM on the main subsample (not replicated on `clean_10k_seed21_disjoint`, where all are level); 100 -> 300 features adds 0.2-0.5 (n.s.); all 1.6-1.9 below the 29 features with predictors; adding the 8 predictors to the 300 gives +1.8-2.0, level with (not above) the 29-feature main SP-SVM. Automatic groups recover the families (ARI up to 0.77) and are stable (0.83-0.97; 0.68 with 8 groups). Report Sections 2.6, 3.4, 4.9; deck slide "wide".
  - **Kernel methods on all variants (24 Nov, Step 16; done, all 60 jobs).** **Balanced class weights, all 15 folds: SP-SVM 94.84% BA (ROC-AUC 0.9877), RBF-SVM 94.79% (0.9800), LR 94.60% (0.9870)**; SP-SVM above LR on 15/15 folds (+0.24, Holm p = 0.0002), level with the RBF-SVM in BA (+0.05, n.s.) and above it in ROC-AUC on 15/15. **No class weights: RBF-SVM 94.27%, SP-SVM 94.14% (ROC-AUC 0.9875 vs 0.9803), LR 93.91%**: the RBF-SVM is 0.14 above SP-SVM (12/15 folds, Holm p = 0.022) because it loses less at the default threshold (0.52 vs 0.71 points); SP-SVM still above LR on 15/15 (+0.22) and best in ROC-AUC. The report's "never below a baseline" claim for all variants is stated for balanced weights. Whole Colab run 9.8 h (SP fold 2.5 h balanced, 1.9 h unweighted). With 20x the training data both kernel methods gain about 0.2 over the linear models. Colab (x86_64, 8 vCPUs, Python 3.13.18, NumPy 2.4.6, scikit-learn 1.6.0): folds identical, RBF fold identical to the Mac (AUC 1.4e-7 apart), SP 10k check one SV off. SP fold about 2.5 h, RBF about 9 min (8 jobs in parallel). Results fetched from Drive with the connector into `results/fullk_*`; report, `REPORT.md` updated with the balanced block. RBF-SVM and the main SP-SVM on all 199,011 clean variants, the same 15 folds as the linear models (`results/final_v2_full_*`), each with and without `class_weight="balanced"` (new estimator option, passed to every stage, direction and the final; a no-op on the balanced subsamples): `scripts/run_full_kernel.py` (one job per call), `scripts/summarise_full_kernel.py` -> `results/fullk_*`. Cost on the Mac: RBF fit grows about n^2 (15 s at 40k, one full fold 5.2 min incl. prediction), SP-SVM 158 s at 40k, about 40-60 min per fold. The local run thrashed (six jobs, 16 GB, swap) and was stopped; the 60 jobs run on Colab (CPU, 51 GB) from a bundle made by `scripts/make_colab_bundle.py` (`colab/`, git-ignored; feature matrix, Mac fold assignments, worker and notebook from `scripts/colab/`; checks reproduce the Mac exactly). Mac reference fold: `results/macref_fullk_rbf_svm_balanced_r0_f0.csv`. Deck: the full 20-slide version of 25 Nov (asked by Doruk) covers this step.
  - **Decision thresholds without class weights (24 Nov, Step 17; done).** Does a training-only threshold close the unweighted gap (RBF-SVM 0.14 above SP-SVM at the default threshold)? **Yes: it is a default-threshold effect.** BA, no weights, default / prior / ba_max_train / oracle_test: SP-SVM 94.14 / 94.78 / 94.81 / 94.86, RBF-SVM 94.27 / 94.69 / 94.83 / 94.90, LR 93.91 / 94.60 / 94.60 / 94.65, linear SVM 93.85 / 94.60 / 94.60 / 94.65. SP-SVM vs RBF-SVM: prior +0.09 (n.s.), ba_max_train −0.02 (n.s.), oracle −0.04; SP-SVM above LR under every rule (+0.19 to +0.22, 15/15). Class weights equal the prior rule for the linear models and are slightly better for the kernel methods (SP-SVM 94.84 balanced, prior −0.06, Holm p = 0.013; RBF-SVM −0.11, n.s.); the prior rule leaves 0.21 to the oracle for the RBF-SVM (0.05-0.08 for the others). Rules in `src/spsvm/thresholds.py` (prior: Platt on out-of-fold training scores, positive if p > training prevalence; ba_max_train; oracle_test = upper bound only). The 30 unweighted kernel fits were redone on Colab with scores saved (`scripts/make_colab_bundle.py thresholds` -> `colab/spsvm_thresholds/`, worker command `scores`; bundle code = commit 6923165; 5.2 h; all 30 folds identical to Step 16); linear models on the laptop (`scripts/run_thresholds_linear.py`); analysis `scripts/summarise_thresholds.py` -> `results/thr_*`. Score files in `results/scores/` (git-ignored; checksums in `results/thr_scores_manifest.csv`). In the final report (25 Nov): rules in Section 3.6 (3.7 since Step 19), paragraph "Thresholds without class weights" in Section 4, a clause in the abstract, discussion and conclusion; PDF rebuilt.
  - **Grouping study (24 Nov, Step 18; done on the 10k subsamples).** Asked by Doruk: training-only rules to split the 29 features into stages, group size or number as user input. `auto_groups.py`: similarity kinds both / values / missing / interaction (supervised), `group_size` cap; `scripts/run_grouping.py` (CLI: `--n-groups`, `--group-size`, `--similarity`, `--random`), `scripts/summarise_grouping.py` -> `results/grouping_<sub>_*` (main `10k_seed0`, replicate `10k_seed21_disjoint`). No rule beats C | A+P (best +0.02, n.s.), none differs from random partitions of the same shape, no rule ever finds C | A+P (correlation puts the predictors with conservation: A | C+P); C | A | P and rules isolating A lose 0.3-0.5; C | A+P ranks best (ROC-AUC). Grouping matters for the view, not accuracy; no Colab run needed. Wide 300 features (`--wide 300`, `results/grouping_<sub>_k300_*`): the same picture (all level with LR and with random partitions; family-like splits rank lowest in ROC-AUC (five correlation groups lowest, the five domains next), mixed stages including random ones rank up to 0.002 higher; the interaction rule is unstable and ignores families). In the final report (25 Nov): rules in Section 3.4, Section 4.10 "How to split the features into stages" with `tables/tab_grouping.tex` (`scripts/make_final_tables.py grouping_table`), a sentence in the abstract, intro, discussion and conclusion; PDF 38 pages.
  - **Groups by dynamic clustering (12-13 Dec, Step 19; done).** Asked by Doruk: carry the dynamic clustering of DC-KNN (Sabri, Verde, Balzanella, Maturo, Tairi, Yahyaouy & Riffi 2024, J. Classif. 41:264-288; a paper Doruk presented) over to feature grouping, as extra tests beside Step 18. `src/spsvm/dc_groups.py` (estimator `auto_group={"method": "dc", ...}`): features as objects, profile = |rank corr| and |missingness corr| with all features; free mode (adaptive weights w ∝ D^{-1/(β-1)}, k groups or size cap) and within-family modes (the paper's separation objective, Eq. 7 with Eq. 12 prototypes, or a compact objective = free mode inside each family; 2 subgroups or silhouette, family kept whole below 0.25); deviations from the paper in the module docstring (Eq. 9 typo, batch allocation, eps, constant variables dropped, β = 2 and 4 since the paper gives none). 17 tests (111 in all). `run_grouping.py --dc`, `summarise_grouping.py <sub> [--wide 300] --dc` -> `results/grouping_<sub>[_k300]_dc_*` (60 fold jobs, 152 min); table `tab_dc.tex` (`make_final_tables.py dc_table`); figure `final_dc_weights.png` (`scripts/figure_dc.py`). 29 features: free mode β = 4, 3 groups finds exactly C | A | P in 13/15 and 14/15 folds (Step 18 correlation: 3/15, 5/15); the compact split of C | A+P separates A from P in 12-15/15; the paper's separation objective is unstable, isolates single features and its prototypes run away (up to 245 on [0,1] profiles; 20,808 on the wide set). Accuracy: no DC rule beats C | A+P (best +0.06, n.s.) or random partitions of the same shape; splitting all three families loses 0.3-0.8, as random halves do (stage count). Wide 300: all DC rules level with LR and random partitions; a few above the five domains (+0.24 to +0.38). Reading: DC reveals the families, not a more accurate split. Final report Sections 3.5 and 4.11 (+ abstract, intro, discussion, conclusion), refs Sabri 2024 (doi), Diday 1971, Diday & Govaert 1977, Huang 2005, Kaufman & Rousseeuw 1990; `\usepackage[T1]{fontenc}` added (Doruk: "most compatible"), so tectonic sets Times like pdfLaTeX; PDF 41 pages. Deck slide 19 (21 slides), `numbers.json` key `dc`.
  - **Progress report (25 Nov, for the 26 Nov submission).** `docs/progress_report/progress_report.tex` -> `SPSVM_progress_report.pdf` (9 pages, elsarticle 3p single column; replaces the 22 Nov 5-page version, kept only in the development history): method, data, protocol, main results, D1-D6, all variants with thresholds, map, wide/grouping studies, progress against the plan, remaining work. All numbers from the final benchmark and Steps 15-18. **Version 2 (25 Nov, asked by Doruk; the one to submit):** `progress_report_v2.tex` -> `SPSVM_progress_report_v2.pdf` (10 pages): results of the main 10k subsample only (main comparison, D1-D6, calibration, leakage, cost, map); the disjoint/30k subsamples, all variants, thresholds, wide features, automatic grouping and the LLM test are written as future directions; no statement that the final report is ready; student number and email under the name, no affiliation, no rules around the abstract. **Version 3 (25 Nov, asked by Doruk):** `progress_report_v3.tex` -> `SPSVM_progress_report_v3.pdf`, the same content shortened to 6 pages (references included): no funnel table, no main-results or ablation figure, data and protocol merged, progress table and future directions condensed. **Version 4 (25 Nov, asked by Doruk):** `progress_report_v4.tex` -> `SPSVM_progress_report_v4.pdf`, 7 pages: version 3 plus the cleaning table and the D1-D6 figure. **Version 5 (25 Nov, asked by Doruk):** `progress_report_v5.tex` -> `SPSVM_progress_report_v5.pdf`, 8 pages: version 4 plus the main-results figure, the fuller future directions of version 2, and the valid points of an outside review (fully nested partition choice 94.58% from `results/std_10k_seed0_summary.csv`; Wilcoxon p-values descriptive; no class weights; balanced prevalence; ACMG-criteria label circularity). The review's typo and figure-overlap points were extraction artefacts (the PDF text layer is correct; D5 skip is -1.03 in `results/final_10k_seed0_summary.csv`).

## 4. Evaluation protocol (non-negotiable)
- **Gene-disjoint splits:** use `GroupKFold` / `StratifiedGroupKFold` with gene as the group, so test genes never appear in training. Repeat with different seeds (at least 5 repeats × 5 folds, or 10 repeated grouped splits).
- **Tuning inside training only:** `C`, `gamma`, stage settings and group order are chosen by inner CV inside the training fold (nested CV). The test fold never informs any choice.
- **Fit inside the training fold:** scaling, imputation, PCA/PLS/LDA and all preprocessing.
- **Metrics:** balanced accuracy, macro-F1, MCC, ROC-AUC; for SP-SVM also a calibration measure (Brier score, reliability plot). Report mean ± sd over repeats.
- **Statistics:** paired Wilcoxon signed-rank tests across repeats/folds for SP-SVM vs. each baseline, with Holm correction for multiple comparisons.
- **Baselines:**
  - linear SVM and RBF-SVM on all features;
  - PCA-2/3, PLS-2/3 and LDA projections followed by RBF-SVM;
  - a one-shot (non-sequential) 2D SVM projection;
  - logistic regression and Gaussian naive Bayes;
  - SVM-RFE (optional).
- **Also report** the random (non-grouped) split once, to show the leakage gap. Label it clearly as optimistic.
- Fix all seeds. Log package versions and the git commit in every results file.

## 5. Suggested code layout
```
src/spsvm/
  estimator.py       # SequentialProjectionSVM(BaseEstimator, ClassifierMixin)
  feature_groups.py  # group definitions for the ClinVar columns
  data.py            # loading, label mapping, filtering, VUS split, circularity filter
  splits.py          # gene-grouped repeated splits
  baselines.py       # baseline pipelines
  evaluate.py        # nested CV runner -> results/*.csv
  plots.py           # 2D maps, stage trajectories, reliability plots
tests/
  test_estimator.py  # shapes; cross-fitting uses OOF; d coordinates; skip-missing-group; sklearn check_estimator where feasible
scripts/
  run_pilot.py
  run_clinvar.py
```

Suggested estimator API:
```python
SequentialProjectionSVM(
    groups,                  # list[list[str|int]] in order, or dict name -> columns
    d=2,
    stage_kernel="rbf",      # "linear" | "rbf"
    C=1.0, gamma="scale",
    cv=5,                    # cross-fitting folds (None = off, for ablation D2)
    second_coord="orth",     # "linear_dir" | "orth" | "residual_pca"
    order="given",           # "given" | "random" | "greedy"
    missing="skip",          # "skip" | "impute" | "indicator"
    final_kernel="rbf",
    calibrate=True,
    random_state=0,
)
.fit(X, y); .predict(X); .predict_proba(X); .decision_function(X)
.transform(X)            # -> z_T, shape (n, d)
.stage_transform(X)      # -> list of z_t for every stage (for trajectory plots)
```
`pilot/spsvm_pilot.py` (`SeqSVM`, linear stages) and `pilot/spsvm_pilot_kernel.py` (`KSeqSVM`, cross-fitted RBF stages) are working prototypes to refactor from.

## 6. Outputs
- `results/*.csv`: one row per (method, repeat, fold) with all metrics, plus a summary CSV.
- `figures/`: the 2D map of test variants coloured by label, VUS projected onto the map, stage-by-stage trajectories for a few example variants, accuracy vs. `d`, and the ablation bar charts for D1–D6.
- `REPORT.md`: a running lab notebook. Every claim cites the CSV rows behind it.
- **Final report:** written in `docs/report_template/` (elsarticle).
- **Slides:** minimal, content-driven academic style (Doruk's preference).

## 7. Working rules
- Ground every claim in numbers you computed. Never invent results or citations.
- When something in this brief turns out to be wrong for the actual data (columns, sizes, label strings), update this file and say what changed.
- Keep runs reproducible: seeds, config files, and logged versions.
- Prefer scikit-learn primitives. Keep the code small and readable.
- Do not add deep-learning dependencies.

## 8. Milestone checklist
- [x] Reproduce the pilot numbers (Section 2) with the refactored estimator (kernel stages exactly; linear stages differ because of cross-fitting; `results/pilot_reproduction_*`).
- [x] Unit tests pass (111: estimator 32, automatic groups 25, dynamic-clustering groups 17, features and baselines 27, thresholds 10).
- [x] Inspect the dataset, fill in "Dataset facts", write the circularity audit, define the feature groups.
- [x] Baselines + SP-SVM on ClinVar, gene-disjoint, nested CV → **progress presentation (19 Nov)** and **report (26 Nov)**.
- [x] Ablations D1–D6, calibration, interpretability; VUS map dropped (no ground truth). Cleaning standard (199,011 clean variants, Step 13), substitution features (add nothing), stage gamma tuning (no change). All re-run on the clean standard in the final benchmark (`results/final_*`, 22 Nov).
- [x] Final figures (`figures/final_*.png`: main results, ablation bars D1–D6, accuracy vs d, robustness, reliability, 2D map with trajectories, data pipeline, protocol).
- [x] Final report drafted: `docs/final_report/final_report.pdf` (elsarticle). Open: author read-through.
- [x] Wide feature set without predictor scores (100/200/300) and automatic groups (23 Nov): in the report and the deck.
- [x] Final presentation built: `docs/SPSVM_final_presentation.pptx` (full version of 25 Nov, 20 slides: adds an outline, all 199,011 variants, thresholds without class weights and the grouping study; slide 19 on dynamic clustering added 13 Dec, 21 slides; numbers from `numbers.json`, now also `fullk`, `thr`, `grouping`, `dc`) + `docs/final_presentation_notes.md`. Presentation on 17 Dec 2026 (on the cover since 13 Dec, `DATE` in `docs/final_deck/build_final_deck.js`). Open: rehearsal.
- [x] (Optional, last) a small local-LLM exploration, clearly separated: `qwen3.5:9b` through Ollama 0.40.16 (installed 22 Nov with the author's approval), 200 held-out variants: 75.5% BA from gene + protein change, 74.5% from the 29 values, SP-SVM 94.0% on the same variants (`results/llm_explore_*`, report Appendix D, `REPORT.md`).
- [x] Wrap-up (13 Dec, v1.0): end-to-end review (tests, every table and the deck numbers rebuilt byte for byte from the results files; DC test files now in a fixed row order), README rewritten, `requirements.txt` pinned (+ statsmodels, biopython), `data/README.md`, report appendix "Code availability" (private repository, tag `v1.0`); git tag `v1.0`; deliverables collected by `scripts/make_submission.py` into `../SPSVM-ClinVar_final_submission/` (+ zip). Drive: `Deliverables 13 Dec 2026` holds the final report, deck and notes of 13 Dec. Open: author read-through, rehearsal, instructor access to the repository. Tag `v1.1` (13 Dec): presentation date 17 Dec on the deck cover; the submission folder is built from `v1.1`.
- [x] Standalone repository (14 Dec): this clean copy made self-contained. The progress deck as presented on 19 Nov is a file (`docs/progress_presentation/SPSVM_progress_presentation_19Nov.pptx`, from development commit `35dd44a`); `scripts/make_submission.py` takes everything from a tag of this repository (default the newest) into `../DC-SP-SVM_final_submission/`; the deck builders use the vendored theme helper `docs/deck_tools/apply_theme.js` (Apache 2.0) and the Node packages pinned in `docs/package.json` (`npm install --prefix docs`), no outside path; the report's code-availability note names this public repository and tag `v1.2` (PDF rebuilt, 41 pages); README explains the results' commit IDs; `pillow` pinned. Tag `v1.2` to be set by Doruk on the commit with these changes. Open: author read-through, rehearsal.
