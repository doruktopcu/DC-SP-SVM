# Lab notebook

This repository (github.com/doruktopcu/DC-SP-SVM, public) is a clean copy, made on 14 Dec 2026, of the project's development repository. It does not carry that repository's history: commit IDs (e.g. `35dd44a`, `6923165`, `2896a19`) and the tags `v1.0` and `v1.1` named in dated entries below, and the `git_commit` column of the results files, refer to the development history. They are kept as a record of what was run.

Every number below is copied from the file named next to it. Data steps are logged in `data/clinvar_base_data_s/data_preprocess.md` (local, git-ignored).

## 2026-10-23: pilot reproduced

`pilot/spsvm_pilot.py` and `pilot/spsvm_pilot_kernel.py` rerun unchanged. All six rows of the CLAUDE.md Section 2 table match to two decimals (e.g. kernel-stage SP-SVM on the synthetic set 75.37 ± 1.33, RBF SVM 79.28 ± 1.29).

## 2026-11-13: first ClinVar results (preliminary)

**Setup**
- Data: balanced subsample, 10,000 variants (5,000 P/LP, 5,000 B/LB), 3,975 genes, seed 0. Source: `results/subsample_counts.csv`.
- Features: only the two groups that cannot be circular, defined in `src/spsvm/feature_groups.py`.
  - Conservation: 9 columns.
  - Allele frequency: 12 columns, `log10(AF + 1e-6)`, with `log1p` on the homozygote count.
- Preprocessing inside each training fold: median imputation with missing indicators, then standardisation.
- Splits: `StratifiedGroupKFold`, 5 folds, gene as the group, repeats 0–2 (15 folds). 0 genes are shared between train and test in every gene-disjoint fold. Random splits share 750–803 genes per fold (`results/baseline_prelim_folds.csv`, column `genes_shared_train_test`).
- **Preliminary:** default hyperparameters (C = 1, gamma = "scale"), no nested CV, no calibration.

**EDA** (`results/eda_group_missingness.csv`, all 209,621 labelled rows)
- The whole allele-frequency group is missing for 58.95% of P/LP but only 5.68% of B/LB variants. Missing here mostly means "not seen in population databases", so missingness carries signal.
- Conservation is missing for 0.98% of variants, protein predictors for 0%, splicing for 93.15%, domain annotations for 66.30%.

**Results: balanced accuracy and ROC-AUC, mean ± sd over 15 gene-disjoint folds**
(`results/baseline_prelim_summary.csv`, `results/spsvm_prelim_summary.csv`)

| Features | Method | Balanced accuracy | ROC-AUC |
|---|---|---|---|
| Conservation | Logistic regression | 0.8228 ± 0.0110 | 0.8917 |
| Conservation | Linear SVM | 0.8218 ± 0.0104 | 0.8908 |
| Conservation | RBF SVM | 0.8250 ± 0.0108 | 0.8840 |
| Allele frequency | Logistic regression | 0.8196 ± 0.0105 | 0.8949 |
| Allele frequency | Linear SVM | 0.8196 ± 0.0100 | 0.8947 |
| Allele frequency | RBF SVM | 0.8172 ± 0.0106 | 0.8682 |
| Both | Logistic regression | 0.8984 ± 0.0073 | 0.9617 |
| Both | Linear SVM | 0.8993 ± 0.0082 | 0.9614 |
| Both | RBF SVM | 0.9003 ± 0.0079 | 0.9483 |
| Both | **SP-SVM, RBF stages, 2D** | **0.8978 ± 0.0083** | **0.9276 ± 0.0114** |

SP-SVM, other metrics: macro-F1 0.8969 ± 0.0094, MCC 0.7949 ± 0.0175. Correlation between the two map coordinates on test variants: 0.858 ± 0.020.

**SP-SVM against each baseline** (paired over the same 15 folds, Wilcoxon signed-rank, Holm across the three baselines; `results/spsvm_vs_baselines_prelim_wilcoxon.csv`)

| Baseline | Δ balanced accuracy (SP-SVM − baseline) | p (Holm) | Δ ROC-AUC | p (Holm) |
|---|---|---|---|---|
| RBF SVM | −0.0026 | 0.031 | −0.0208 | 0.0002 |
| Linear SVM | −0.0015 | 0.30 | −0.0338 | 0.0002 |
| Logistic regression | −0.0006 | 0.78 | −0.0341 | 0.0002 |

Caveat: folds from different repeats share training data, so these p-values are optimistic.

**Leakage gap** (`results/baseline_prelim_summary.csv`, both groups, random split): RBF SVM 0.9006 ± 0.0073 against 0.9003 gene-disjoint. There is no visible gap with these two groups. They carry no gene-specific learned information, so this is expected. The check has to be repeated once protein-level predictors are added.

**Reading**
- In 2D, SP-SVM keeps the balanced accuracy of the linear models. It is 0.26 points below the full RBF SVM.
- Its ranking (ROC-AUC) is clearly worse. The two coordinates correlate at 0.86, so the second coordinate adds little. This is the issue design choice D4 is meant to fix.
- Combining the two groups adds about 7.5 points over either group alone, which the stagewise map shows directly (`figures/spsvm_prelim_map.png`).

**Figures**: `figures/eda_class_balance.png`, `figures/eda_group_missingness.png`, `figures/eda_feature_distributions.png`, `figures/spsvm_prelim_map.png` (repeat 0, fold 0, 1,963 test variants).

**Scripts**: `scripts/extract_groups.py`, `scripts/draw_subsample.py`, `scripts/eda_figures.py`, `scripts/run_baselines_prelim.py`, `scripts/run_spsvm_prelim.py`, `scripts/compare_prelim.py`. Results files record the git commit as `5377dbe+uncommitted`: these scripts were not committed when they ran.

## 2026-11-14: circularity audit and a third feature group (preliminary)

**Audit** (`results/feature_audit.md`): 18 protein-level predictors checked against their papers.
- Removed, trained on ClinVar or HGMD (6): REVEL, VEST, BayesDel, ClinPred, MetaRNN, VARITY.
- Held out as a conservative choice (4): MetaSVM, MetaLR, PolyPhen-2 (UniProt disease labels), CADD (PolyPhen and SIFT among its inputs).
- Kept (8): SIFT, PROVEAN, MutationAssessor, LRT, EVE, ESM1b, PrimateAI, AlphaMissense (continuous score only). Caveats are listed in the audit file.

**Setup**: as on 13 Nov (same subsample, same 15 gene-disjoint folds, default hyperparameters, no nested CV), with the 8 kept predictors as a third group. Code at commit `4e96daa`.

**Results: mean ± sd over 15 gene-disjoint folds** (`results/baseline_prelim_summary.csv`, `results/spsvm_prelim3_summary.csv`)

| Features | Method | Balanced accuracy | ROC-AUC |
|---|---|---|---|
| Protein predictors only | Logistic regression | 0.9156 ± 0.0066 | 0.9684 |
| Protein predictors only | Linear SVM | 0.9163 ± 0.0065 | 0.9681 |
| Protein predictors only | RBF SVM | 0.9186 ± 0.0066 | 0.9580 |
| All three groups | Logistic regression | 0.9414 ± 0.0042 | 0.9850 |
| All three groups | Linear SVM | 0.9413 ± 0.0046 | 0.9850 |
| All three groups | RBF SVM | 0.9450 ± 0.0050 | 0.9826 |
| All three groups | **SP-SVM, 3 RBF stages, 2D** | **0.9413 ± 0.0034** | **0.9588 ± 0.0030** |

SP-SVM, other metrics: macro-F1 0.9409 ± 0.0034, MCC 0.8820 ± 0.0068. Correlation between the two map coordinates: 0.923 ± 0.006 (up from 0.858 with two stages).

**SP-SVM against each baseline, all three groups** (paired Wilcoxon, Holm; `results/spsvm3_vs_baselines_prelim_wilcoxon.csv`)

| Baseline | Δ balanced accuracy | p (Holm) | Δ ROC-AUC | p (Holm) |
|---|---|---|---|---|
| RBF SVM | −0.0037 | 0.013 | −0.0238 | 0.0002 |
| Linear SVM | +0.0001 | 1.00 | −0.0263 | 0.0002 |
| Logistic regression | −0.0001 | 1.00 | −0.0263 | 0.0002 |

The same caveat applies: folds from different repeats share training data, so the p-values are optimistic.

**Leakage gap, all three groups** (`results/baseline_prelim_summary.csv`): RBF SVM 0.9471 ± 0.0048 on random splits against 0.9450 ± 0.0050 gene-disjoint, a gap of 0.21 points. Linear SVM: 0.9419 against 0.9413. A small gap appears once protein-level predictors are in, where there was none with two groups.

**Reading**
- The third group adds about 4.4 points of balanced accuracy for every method (0.900 → 0.945 for the RBF SVM).
- SP-SVM again matches the linear models and is 0.37 points below the full RBF SVM.
- The ROC-AUC shortfall stays at 0.024–0.026, and the coordinates are now 0.92 correlated. The map is close to one-dimensional, so D4 (an informative second coordinate) is the first design study to do.

**Figure**: `figures/spsvm_prelim3_map.png` (repeat 0, fold 0, 1,963 test variants, three stages). The two-stage outputs from 13 Nov are unchanged.

## 2026-11-17: low-dimensional baselines, residual second coordinate, full results table (preliminary)

**Setup**: same subsample and the same 15 gene-disjoint folds as before, all three audited groups (29 features), default hyperparameters, no nested CV. New code:
- `src/spsvm/baselines.py`: PCA-2/3, PLS-2/3, LDA-1 and a one-shot 2D SVM projection, each followed by an RBF SVM, plus Gaussian naive Bayes. All preprocessing is fitted in the training fold.
- `second_coord="residual"` option in `src/spsvm/estimator.py` (design choice D4). Each stage input column is regressed on the stage score, and the linear-SVM direction is fitted on the residuals.

**Results** (`results/results_table_prelim.csv` / `.md`, made by `scripts/make_results_table.py`; figure `figures/results_dotplot.png`)

| Method | Dimensions | Balanced accuracy (%) | MCC | ROC-AUC |
|---|---|---|---|---|
| RBF SVM | 29 | 94.50 ± 0.50 | 0.889 | 0.983 |
| Logistic regression | 29 | 94.14 ± 0.42 | 0.882 | 0.985 |
| Linear SVM | 29 | 94.13 ± 0.46 | 0.882 | 0.985 |
| SP-SVM, 3 stages (pilot 2nd coordinate) | 2 | 94.13 ± 0.34 | 0.882 | 0.959 |
| One-shot 2D SVM projection + RBF SVM | 2 | 94.12 ± 0.43 | 0.882 | 0.965 |
| SP-SVM, 3 stages (residual 2nd coordinate) | 2 | 93.92 ± 0.38 | 0.878 | 0.961 |
| PLS-3 + RBF SVM | 3 | 93.58 ± 0.48 | 0.871 | 0.973 |
| LDA-1 + RBF SVM | 1 | 93.55 ± 0.54 | 0.870 | 0.964 |
| PLS-2 + RBF SVM | 2 | 93.16 ± 0.34 | 0.862 | 0.967 |
| PCA-3 + RBF SVM | 3 | 91.53 ± 0.56 | 0.830 | 0.960 |
| PCA-2 + RBF SVM | 2 | 91.43 ± 0.56 | 0.828 | 0.954 |
| Gaussian naive Bayes | 29 | 89.44 ± 0.70 | 0.790 | 0.953 |

**Paired tests**: SP-SVM (pilot coordinate) against each method, Wilcoxon over 15 folds with Holm across 11 methods (same CSV).
- Balanced accuracy: higher than PCA-2 (+2.71 points, p = 0.0007), PCA-3 (+2.60, p = 0.0007), PLS-2 (+0.97, p = 0.0007), PLS-3 (+0.55, p = 0.0009), LDA-1 (+0.58, p = 0.0037) and naive Bayes (+4.69, p = 0.0007).
- No difference from the one-shot 2D projection, logistic regression or the linear SVM (p = 1.0).
- Lower than the RBF SVM (−0.37, p = 0.021).
- ROC-AUC: significantly lower than every other method (e.g. −0.008 against PLS-2, −0.006 against the one-shot projection, both p = 0.0007), except PCA-2 and PCA-3 (no significant difference, p = 0.07 and 0.76) and naive Bayes (SP-SVM higher, +0.005, p = 0.002).

**Residual second coordinate** (`results/spsvm_prelim3_resid_summary.csv`):
- Coordinate correlation drops from 0.923 to −0.020 ± 0.043. The map uses both axes (`figures/spsvm_prelim3_resid_map.png`).
- ROC-AUC goes from 0.9588 to 0.9612 (+0.0025, Holm p = 0.045).
- Balanced accuracy goes from 94.13 to 93.92 (−0.21, Holm p = 0.041).
- So it gives a more readable map and slightly better ranking, at a small accuracy cost. It does not close the ROC-AUC gap to PLS-2 or the one-shot projection.

**Stage progression** (`results/spsvm_prelim1_summary.csv`, `figures/stage_progression.png`): one-stage SP-SVM on conservation gets 82.59 ± 1.06, against 82.50 for the RBF SVM on the same features. SP-SVM tracks the full-feature RBF SVM at every stage: 82.6 → 89.8 → 94.1 against 82.5 → 90.0 → 94.5.

**Reading**: on accuracy, SP-SVM is the best of the 1–3D methods, tied with the one-shot 2D projection. Its distinguishing property is the stagewise map, not a higher score. Ranking (ROC-AUC) is the open problem for D4 and tuning.

**Figures**: `figures/method_diagram.png`, `figures/stage_progression.png`, `figures/results_dotplot.png`, `figures/spsvm_prelim1_map.png`, `figures/spsvm_prelim3_resid_map.png`. Results files record the commit as `5c8fe83+uncommitted`.

## 2026-11-18: exploratory variants of SP-SVM (steps 1–4, not final)

Same 10k subsample, same 15 gene-disjoint folds, three audited groups, default hyperparameters. Control = current three-stage pilot-coordinate SP-SVM (reproduces 94.13% / 0.959). Script: `scripts/run_spsvm_variants.py` (commit with this entry). Results: `results/spsvm_variants_summary.csv`, `results/spsvm_variants_folds.csv`. Paired Wilcoxon vs control, Holm across variants. **Exploratory**: the variants are compared on the test folds, so no setting here is final until nested CV.

| Variant | Balanced acc. (%) | Δ BA (pts), Holm p | ROC-AUC | Δ AUC, Holm p | Coord. corr. |
|---|---|---|---|---|---|
| Control (RBF stages, RBF final) | 94.13 | — | 0.9588 | — | 0.923 |
| Step 1: logistic-regression final | 94.07 | −0.06, p = 0.44 | **0.9836** | **+0.025, p = 0.0005** | 0.923 |
| Step 1: RBF final, C by inner CV | 94.12 | −0.01, p = 1.00 | 0.9632 | +0.004, p = 0.0005 | 0.923 |
| Step 2: cross-fitting off | 93.95 | −0.18, p = 0.52 | 0.9555 | −0.003, p = 0.027 | 0.930 |
| Step 3: linear stages | 93.85 | −0.28, p = 0.0016 | 0.9648 | +0.006, p = 0.0005 | **1.000** |
| Step 4: order A-C-P | 94.04 | −0.09, p = 0.91 | 0.9590 | +0.0002, p = 1.00 | 0.929 |
| Step 4: order A-P-C | 94.15 | +0.02, p = 1.00 | 0.9610 | +0.002, p = 0.17 | 0.974 |
| Step 4: order C-P-A | 94.29 | +0.15, p = 1.00 | 0.9544 | −0.004, p = 0.0007 | 0.885 |
| Step 4: order P-A-C | 94.21 | +0.08, p = 1.00 | 0.9591 | +0.0003, p = 1.00 | 0.956 |
| Step 4: order P-C-A | 94.16 | +0.03, p = 1.00 | 0.9557 | −0.003, p = 0.027 | 0.880 |

**Reading**
- **The ranking gap came mostly from the final classifier, not the representation.** A logistic regression on the same 2D map raises ROC-AUC to 0.984, close to the full-feature baselines (0.985 for logistic regression, 0.983 for the RBF SVM), with no change in balanced accuracy. It passes the decision rule and is the first candidate to test with nested CV.
- **Cross-fitting helps a little.** Turning it off costs 0.003 AUC (significant) and 0.18 accuracy points (not significant). The effect is small on this dataset.
- **Linear stages make the map one-dimensional.** Coordinate correlation goes to 1.000, and accuracy drops 0.28 points (significant). Their AUC gain does not carry over to a second dimension, so this variant is rejected.
- **Group order barely matters.** Balanced accuracy stays within 0.15 points across all six orders. Two orders lower ROC-AUC significantly. The current order (C-A-P) is kept.
- The control reproduces the earlier three-stage result exactly, so the variant comparisons are on the same footing.

**Next**: steps 5 and 6 are not run. Step 5 is the residual coordinate combined with the logistic-regression final. Step 6 (d = 3) needs estimator code that does not exist yet.

## 2026-11-18: step 5, residual second coordinate (exploratory)

Script: `scripts/run_step5_residual.py`. Same 15 gene-disjoint folds and three groups (C-A-P). Control and logistic-regression rows are reused from `results/spsvm_variants_folds.csv`. New rows: `results/spsvm_step5_folds.csv`, summary `results/spsvm_step5_summary.csv`. Holm correction across the three variants in the summary file (the two new ones plus the logistic-regression reference), so these p-values are not on the same Holm family as the step 1–4 table (nine variants). Compare the means, not the p-values, across the two tables.

| Variant | Balanced acc. (%) | Δ BA vs control, Holm p | ROC-AUC | Δ AUC vs control, Holm p | Coord. corr. |
|---|---|---|---|---|---|
| Control (RBF stages, RBF final) | 94.13 | — | 0.9588 | — | 0.923 |
| Step 1: logistic-regression final (reference) | 94.07 | −0.06, p = 0.17 | 0.9836 | +0.025, p = 0.0002 | 0.923 |
| Step 5: residual coordinate, RBF final | 93.96 | −0.17, p = 0.66 | 0.9610 | +0.002, p = 0.083 | −0.013 |
| Step 5: residual coordinate, logistic-regression final | 93.86 | −0.27, p = 0.66 | 0.9827 | +0.024, p = 0.0002 | −0.013 |

**Reading**
- **The residual coordinate removes the redundancy.** Correlation between the two map axes falls from 0.92 to about −0.01, which is the decorrelation D4 was meant to achieve.
- **It does not improve accuracy or ranking.** With the logistic-regression final, ROC-AUC is 0.983 (0.0009 below the non-residual logistic variant), and balanced accuracy is 0.2 points lower (not significant after Holm). With the RBF final, AUC gains 0.002, not significant.
- **Decision:** keep the pilot second coordinate (`linear_dir`) as the default. The residual option stays in the code as an ablation (D4). The logistic-regression final remains the main candidate, pending nested CV.
- The logistic-regression step-1 row is shown only as a reference; its p-values are against the control, as in the step 1–4 table.

**Next**: nested CV on the logistic-regression final (tuning inside each training fold), then step 6 (d = 3).

## 2026-11-18: nested CV for the logistic-regression final

Script: `scripts/run_nested_final.py` (about 7 min). Outer loop: the same 15 gene-disjoint folds. Inner loop: inside each outer training fold, 3 gene-grouped folds score two candidate finals (logistic regression; RBF SVM with C = 1) by mean ROC-AUC. The winner is refit on the outer training fold and scored on the outer test fold. Results: `results/nested_final_folds.csv`, `results/nested_final_summary.csv`. Fixed-final rows are reused from `results/spsvm_variants_folds.csv`. Holm correction across the two comparisons against the fixed RBF final.

| Final classifier | Balanced acc. (%) | Macro-F1 | MCC | ROC-AUC | Δ AUC vs fixed RBF, Holm p |
|---|---|---|---|---|---|
| Fixed RBF (C = 1), control | 94.13 | 0.9409 | 0.8820 | 0.9588 | — |
| Fixed logistic regression | 94.07 | 0.9402 | 0.8807 | 0.9836 | +0.025, p = 0.0001 |
| **Nested choice (chosen inside each fold)** | 93.99 | 0.9399 | 0.8800 | **0.9837** | +0.025, p = 0.0001 |

**Choice counts:** the inner loop picked logistic regression in 15 of 15 outer folds.

**Reading**
- The logistic-regression final is confirmed. When the choice is made inside the training data, it wins in every fold, and the nested result matches the fixed-logreg result (AUC 0.9837 vs 0.9836).
- Accuracy is unchanged: the nested balanced accuracy is 0.14 points below the RBF final (Holm p = 0.42, not significant).
- **Limits.** Only two finals were compared. The stage C and gamma were not tuned in the nested loop; the 2D map's stage settings still use defaults. This confirms the final-classifier choice only.

**Next**: step 6 (d = 3), which needs estimator code for a third coordinate.

## 2026-11-18: step 6, map dimension d = 3 and 4 (exploratory, D6)

Estimator change: new parameter `d` (default 2). Extra coordinates are further linear-SVM directions, each fitted after deflating the earlier ones out of the stage input, so the d − 1 directions are orthonormal. d = 2 reproduces the previous output exactly (checked on three configurations: default, residual, logistic-regression final). Unit tests: 21 pass (`tests/test_estimator.py`, 6 new for d). Script: `scripts/run_step6_d3.py`. Results: `results/spsvm_step6_folds.csv`, `results/spsvm_step6_summary.csv`. Same 15 gene-disjoint folds and three groups (C-A-P). Each d > 2 variant is paired with its d = 2 counterpart from `results/spsvm_variants_folds.csv`; paired Wilcoxon, Holm across the three comparisons.

| Variant | d | Balanced acc. (%) | Δ BA vs d = 2, Holm p | ROC-AUC | Δ AUC vs d = 2, Holm p | Mean abs. coord. corr. |
|---|---|---|---|---|---|---|
| Control (RBF final) | 2 | 94.13 | — | 0.9588 | — | 0.923 |
| RBF final | 3 | 94.09 | −0.04, p = 1.0 | 0.9580 | −0.0008, p = 1.0 | 0.943 |
| Logistic-regression final | 2 | 94.07 | — | 0.9836 | — | 0.923 |
| Logistic-regression final | 3 | 93.98 | −0.09, p = 1.0 | 0.9838 | +0.0002, p = 1.0 | 0.943 |
| Logistic-regression final | 4 | 93.96 | −0.11, p = 1.0 | 0.9838 | +0.0002, p = 1.0 | 0.946 |

**Reading**
- **A third or fourth coordinate adds nothing.** Balanced accuracy and ROC-AUC change by less than 0.001 in AUC and 0.11 points in accuracy, none significant. The 2D map is enough on this data.
- **The extra coordinates are redundant.** Mean absolute correlation between coordinates rises from 0.92 (d = 2) to 0.94–0.95, so the added directions mostly repeat what the stage score already carries. Because each stage input includes the previous stage's output, later directions are dominated by the earlier scores.
- **Decision:** keep d = 2 as the default; it is the interpretable setting the project is about, and higher d costs a little accuracy and spread (balanced-accuracy sd 0.0053 vs 0.0034) for no ranking gain. d = 3 stays in the code for the D6 ablation.
- Limits: one dataset subsample, default hyperparameters, d not tuned in a nested loop. The d = 2 vs 3 comparison on the full ablation figure still needs the stage-size part of D6.

**Next**: remaining checklist items are skip-missing-group (D5), the VUS source, and the final figures.


## 2026-11-20: detailed progress report, data audit and re-run in one environment

**Report.** `docs/progress_report/SPSVM_progress_report_full.tex/.pdf` (34 pages: introduction, data curation, method, results, discussion, appendices). Tables in `docs/progress_report/tables/` are generated by `scripts/make_report_tables.py` from `results/*.csv`; flow charts and data figures by `scripts/figures_report.py`; descriptive data tables by `scripts/data_summary.py`; checksums by `scripts/data_manifest.py` (`results/data_manifest.csv`).

**Data audit (no data changed; logged in data_preprocess.md Steps 11-12 and EXTRACTION.md).**
- ClinVar's missense filter matches any transcript; on OpenCRAVAT's MANE transcript only 95.0% of the 209,640 variants are `MIS`. The non-missense ones are class-skewed (`results/data_summary_consequence.csv`); the 10k subsample holds 437 of them (181 pathogenic, 256 benign).
- Review status: 67.0% single submitter, 30.5% multiple submitters, 2.4% expert panel; 33 rows have 0 stars ("no assertion criteria provided").
- 53 annotated rows share an input line (25 variants, 28 extra rows); none in the subsample.
- Module versions read from the result database; EXTRACTION.md corrected (metasvm/metalr 1.1.0).

**Version dependence found.** `StratifiedGroupKFold` gives different folds in scikit-learn 1.6.0 and 1.8.0 (0 of 15 test folds equal; `results/env_consistency.csv`). The nested, step-5 and step-6 runs of 18 Nov had used 1.8.0 while their reference rows came from 1.6.0, so their paired comparisons were not on identical folds. They were re-run with Python 3.12.1 / scikit-learn 1.6.0 / NumPy 1.26.4 / pandas 2.2.3 (the environment of all other results). **Erratum for the 18 Nov entries and anything built from them (6- and 16-slide decks, 5-page report):**

| Quantity | Earlier (mixed versions) | Corrected (one environment) |
|---|---|---|
| Nested logistic final, balanced acc. | 93.99 ± 0.55, AUC 0.9837 | 94.07 ± 0.34, AUC 0.9836 (equals the fixed logistic final: chosen in 15/15 folds) |
| Residual 2nd coordinate (RBF final) | -0.17 pts, n.s. | -0.21 pts, Holm p = 0.021; AUC +0.0025 (p = 0.015) |
| Residual + logistic final | 93.86%, AUC 0.9827 | 93.76%, AUC 0.9825 |
| d = 3 / d = 4 (logistic final) | -0.09 / -0.11 pts | +0.01 / +0.00 pts; AUC unchanged |
| d = 3 (RBF final) | -0.04 pts | +0.05 pts, AUC -0.0006 |
| Fit time, SP-SVM vs linear SVM | about 130x | about 149x (7.6 s vs 0.05 s; RBF-SVM 0.35 s) |
| Pooled 5-fold report, SP-SVM (logistic final) | acc. 0.9403, AUC 0.9836 | acc. 0.9401, AUC 0.9830; linear SVM 0.9405, RBF-SVM 0.9448 |

The conclusions do not change (logistic final classifier fixes the ranking; no design change helps; d > 2 adds nothing; SP-SVM is far slower). Files: `results/nested_final_*`, `spsvm_step5_*`, `spsvm_step6_*`, `classification_report_*`, `timing_benchmark.csv` (all now record versions).

**New checks.**
- WDBC (now with versions logged): SP-SVM with the logistic final classifier reaches 97.46% / AUC 0.9936 (RBF final 97.16% / 0.9833), so the ranking gap closes there too.
- Missense-only sensitivity (`scripts/run_missense_only_sensitivity.py`, `results/missense_only_*`): baselines change by -0.08 to +0.03 points; SP-SVM loses 0.33 (RBF final, 93.81%) and 0.38 (logistic final, 93.69%) points; ROC-AUC conclusion unchanged (0.985 vs 0.966).

**Open decisions.** Restrict the data to missense on the primary transcript? Drop the 33 zero-star rows and the 14 undecided many-level columns? The ClinVar release shown on the website at download time was not recorded.


## 2026-11-21: more data (all labelled variants; 30k subsample)

Script `scripts/run_full_data.py` (modes `full` and `scale`), Python 3.12.1 / scikit-learn 1.6.0. Same gene-disjoint 5 x 3 protocol, default hyperparameters. Results: `results/full_data_{folds,summary}.csv`, `results/scale30k_{folds,summary}.csv`; the 30k subsample is `data/clinvar_base_data_s/subsample_30k_seed0.csv.gz` (15,000 per class, seed 0, 7,421 genes; checksum in `results/data_manifest.csv`).

**All 208,827 labelled variants with a gene (29.8% positive; about 167k train / 42k test per fold), linear models only:**

| Model | Bal. acc. (%) | MCC | ROC-AUC | Fit (s) |
|---|---|---|---|---|
| Logistic regression | 93.77 ± 0.52 | 0.877 | 0.9865 | 1.4 |
| Linear SVM | 93.73 ± 0.53 | 0.877 | 0.9864 | 2.0 |
| Gaussian naive Bayes | 89.60 ± 0.59 | 0.748 | 0.954 | 0.5 |
| Logistic regression, balanced class weights | 94.45 ± 0.44 | 0.869 | 0.9865 | 1.5 |
| Linear SVM, balanced class weights | 94.45 ± 0.44 | 0.869 | 0.9865 | 1.7 |

21x more training data changes ROC-AUC by +0.001: the linear models are saturated on these 29 features. The lower balanced accuracy than at 10k (94.14) reflects the natural class ratio (balanced class weights give 94.45).

**30,000-variant balanced subsample (24k train / 6k test per fold), all methods:**

| Method | Bal. acc. (%) | MCC | ROC-AUC | Fit (s) | Growth vs 8k train |
|---|---|---|---|---|---|
| RBF-SVM | 94.70 ± 0.65 | 0.893 | 0.9835 | 2.9 | 8x |
| Logistic regression | 94.43 ± 0.56 | 0.888 | 0.9865 | 0.2 | 3x |
| Linear SVM | 94.42 ± 0.55 | 0.888 | 0.9865 | 0.2 | 4x |
| SP-SVM, RBF final | 94.35 ± 0.46 | 0.886 | 0.9648 | 59.1 | 8x |
| SP-SVM, logistic final | 94.25 ± 0.49 | 0.884 | 0.9854 | 56.9 | 8x |

SP-SVM (logistic final) is 0.46 points below the RBF-SVM (Holm p = 0.002) and 0.17 below the linear models (p = 0.016); the ROC-AUC result holds (0.985 vs 0.965 with the RBF final). Fit time grows about 8x for 3x the variants (quadratic law: 9x); a full-data SP-SVM fit would take about 45 min (extrapolation), 15 folds about half a day; not run. RBF-SVM and SP-SVM were not run on all variants. Detailed report: Section 4.8.


## 2026-11-21: the remaining studies (all run in Python 3.12.1 / scikit-learn 1.6.0)

Script `scripts/run_remaining.py <mode>`; results in `results/<mode>_{folds,summary}.csv`. Estimator additions (default output verified identical to the previous version): `add_indicator`, `missing="skip"`, `second_coord="orth"`. Unit tests: 29 pass (run in Python 3.11.9 / scikit-learn 1.8.0, where pytest is installed). Detailed report: Section 4.9.

| Study | Result (10k subsample, 15 gene-disjoint folds unless stated) |
|---|---|
| Pilot reproduction (`pilot_reproduction_*`) | Baselines and kernel-stage SP-SVM reproduce the pilot (WDBC 96.91, synthetic 75.37). Linear stages: WDBC 96.86 (pilot 96.94); synthetic 60.5 (pilot 68.4); with cross-fitting off 68.46 (`pilot_linear_crossfit_check_*`). |
| Leakage gap (`random_split_*`) | Random split is +0.06 to +0.21 points over gene-disjoint (RBF-SVM +0.21, SP-SVM logistic final +0.09). |
| Calibration (`calibration_*`) | Brier / ECE: logistic regression 0.0446 / 0.0142; SP-SVM logistic final 0.0465 / 0.0149; RBF-SVM + Platt 0.0433 / 0.0178. Figure `figures/report_reliability.png`. |
| SVM-RFE (`svm_rfe_*`) | 2 features 89.58%, 3 features 90.84%, 10 features 93.58%, 20 features 93.88% (SP-SVM 2D: 94.07). |
| D1/D4 with orthogonal 2nd axis (`orth_*`) | RBF stages + orth: 93.82 (RBF final), 93.69 (logistic final), corr 0.86; linear stages + orth: 93.85 / 93.89, corr 0.98. All below the reference by 0.18-0.38 points (p < 0.05). **The first D1 result (corr 1.00) was an artefact of using the same direction twice.** |
| D5 (`indicator_*`) | No missing indicators: logistic regression -1.42, RBF-SVM -1.21, SP-SVM -1.39 points (p < 0.001). Skip a stage with a missing group: 93.38 (-0.69). Whole AF group missing for 32.5% of the subsample. |
| D6 stage size (`stagesize_*`) | 1 stage 94.38; 2 stages C+A \| P 94.19; **2 stages C \| A+P 94.51 (AUC 0.9857)**; 3 stages 94.07; 6 stages 93.80. |
| Nested choice of the partition (`partition_nested_*`) | Chosen C \| A+P in 14/15 folds; **94.50 ± 0.38, AUC 0.9857**; +0.43 over 3 stages (p < 0.001); equal to RBF-SVM in accuracy (p = 0.60), higher AUC (+0.0031, p < 0.001); +0.36 over logistic regression. |
| D3 greedy order (`greedy_order_*`) | P-A-C chosen in 15/15 folds; 94.13 (+0.06, p = 0.49). |
| Nested tuning (`tuned_*`) | Logistic regression 94.11, linear SVM 94.12, RBF-SVM (C, gamma) 94.42, SP-SVM stage C 94.08: no change from defaults (largest -0.08, n.s.). |

The main technical goal of the proposal (close the gap to the full RBF-SVM with a 2D map) is met by the two-stage design, selected by nested CV on one subsample. Not run: map of variants of uncertain significance (no VUS source), amino-acid substitution features, stage gamma tuning, two-stage design on the 30k subsample. The 5-page report and both slide decks do not contain these results.


## 2026-11-22: robustness of the two-stage result

Script `scripts/run_robustness.py` (Python 3.12.1 / scikit-learn 1.6.0). Results: `results/robust_seed{11,12,13}_{folds,summary}.csv`, `results/robust_scale30k_{folds,summary}.csv`; the fresh subsamples are `data/clinvar_base_data_s/subsample_10k_seed{11,12,13}_new.csv.gz` (5,000 per class each, excluding every variant of the main 10k subsample; about 4,000 genes each).

| Data | RBF-SVM | 3 stages | 2 stages (C \| A+P) | Delta vs RBF-SVM | Delta vs 3 stages |
|---|---|---|---|---|
| Main 10k (nested choice) | 94.50 | 94.07 | 94.50 | +0.00 (n.s.) | +0.43 (p < 0.001) |
| Fresh draw seed 11 (nested choice) | 94.67 | 94.42 | 94.71 | +0.04 (n.s.) | +0.29 (p = 0.005) |
| Fresh draw seed 12 (nested choice) | 94.38 | 93.75 | 94.32 | -0.06 (n.s.) | +0.57 (p < 0.001) |
| Fresh draw seed 13 (nested choice) | 94.37 | 93.90 | 94.38 | +0.01 (n.s.) | +0.47 (p < 0.001) |
| 30k subsample (pre-specified partition) | 94.70 | 94.25 | 94.89 | +0.19 (n.s.) | +0.64 (p < 0.001) |

Nested partition choice on the fresh draws: C | A+P in 8, 11 and 15 of 15 folds; one stage in 6, 4 and 0; three stages in 1. ROC-AUC of the two-stage design is above the RBF-SVM's by 0.0023 to 0.0039 on every data set (p <= 0.0003). **Correction:** a two-stage fit is not cheaper than three stages (30k: 71 s vs 57 s; one stage 24 s), contrary to what the first version of the discussion said. Caveats: the draws share the ClinVar export and the gene pool; the five partition candidates were defined by the author. Detailed report: Section 4.9 (Table "two-stage design on five data sets"); the 5-page report and both decks carry one sentence on it.

## 22 Nov 2026: cleaning standard, substitution features, stage gamma, interpretability

**Decisions.** (1) Dataset identified by its download date, 23.10.2026 (release date not recorded). (2) VUS are not used and the VUS map is dropped: there is no ground truth for them. (3) One cleaning standard (`scripts/build_clean_dataset.py`, `results/clean_funnel.csv`, Step 13 of `data_preprocess.md`): 209,792 export rows -> 209,640 annotated -> 209,612 one row per input line -> 209,593 labelled -> 209,560 at least one star -> **199,011 missense on the primary transcript** (60,072 pathogenic, 138,939 benign, 15,052 genes). All results below use balanced 10k subsamples (5,000 per class) of this clean set (`clean_10k_seed0`), gene-disjoint 5 x 3 folds, Python 3.12.1 / scikit-learn 1.6.0. They are NOT paired with the earlier tables (different variants).

**Amino-acid change.** `base__achange` is available; 19 substitution features were built (BLOSUM62, Grantham, hydropathy, volume, polarity, charge, flags, transition/transversion; `src/spsvm/substitution.py`, Grantham validated on 11 published pairs within 1 unit).

Benchmark (`scripts/run_standard.py`, `scripts/summarise_standard.py`; `results/std_10k_seed0_{folds,summary}.csv`), balanced accuracy %, 15 folds, paired Wilcoxon with Holm vs the RBF-SVM on 29 features:

| Method | BA | ROC-AUC | Delta vs RBF-29 (Holm p) |
|---|---|---|---|
| Logistic regression, 29 / 48 features | 94.49 / 94.41 | 0.9877 / 0.9877 | +0.08 / +0.01 (n.s.) |
| Linear SVM, 29 / 48 | 94.52 / 94.50 | 0.9877 / 0.9878 | +0.12 / +0.10 (n.s.) |
| RBF-SVM, 29 / 48 | 94.40 / 94.47 | 0.9843 / 0.9854 | 0 / +0.06 (n.s.) |
| SP-SVM 3 stages C, A, P | 94.32 | 0.9861 | -0.09 (n.s.) |
| SP-SVM 2 stages C \| A+P | 94.62 | 0.9880 | +0.21 (0.024) |
| SP-SVM 3 stages C \| A+P \| S | 94.61 | 0.9879 | +0.21 (0.001) |
| SP-SVM 4 stages C, A, P, S | 94.23 | 0.9862 | -0.18 (n.s.) |
| Nested choice of partition (inner CV) | 94.58 | 0.9880 | +0.17 (0.032) |

- **Substitution group adds nothing**: 2 stages 94.62 vs 94.61 with S; RBF 94.40 -> 94.47; permutation importance of S on the final model -0.0004 (conservation 0.032, allele frequency 0.091, protein predictors 0.202). The predictors in P (AlphaMissense, ESM1b, SIFT, PROVEAN, etc.; REVEL is not among them, it was removed by the circularity audit) already encode substitution effects. The 4-stage design is worse than 2 stages (the same pattern as before: fewer, larger stages).
- **Stage gamma** (multiplier of sklearn's "scale", grid 0.25 to 4, outer sweep and nested inner-CV choice, `gamma_*` rows): BA 94.54 / 94.57 / 94.61 / 94.61 / 94.60; nested choice 94.61 (chosen x4 in 7, x2 in 6, x1 in 1, x0.25 in 1 of 15 folds). Tuning gamma changes nothing (flat within 0.07).
- On the clean data the two-stage SP-SVM is +0.21 points above the RBF-SVM (Holm p 0.024) and +0.1 above the linear baselines (n.s.): the baselines are all within 0.2 points, so differences are small; ROC-AUC 0.988 vs 0.984 for the RBF-SVM. Fit time 9 s (2 stages) vs 1.4 s (RBF-SVM), 0.2 s (linear SVM) at 8,000 training variants.

**Interpretability** (`scripts/run_interpret.py`; `results/interp_*.csv`, `figures/interp_overview.png`; first fold of repeat 0, 4 stages): AUC of the stage score on unseen genes 0.893 (C), 0.949 (+A), 0.979 (+P), 0.983 (+S); balanced accuracy 82.4, 90.3, 93.6, 94.0. Class flips between stages: C -> A 274 (215 corrected, 59 broken), A -> P 153 (110 / 43), P -> S 28 (18 / 10). The two map coordinates are strongly correlated (0.83 to 0.96) and the final map is close to a one-dimensional ridge from benign to pathogenic. This is one fold, descriptive, not a test.

Not changed: earlier tables (old 10k subsample) stay as reported; the new clean-data numbers are a separate, standard benchmark.


## 22 Nov 2026: final benchmark on the clean standard (all numbers of the final report)

**One protocol for everything.** Script `scripts/run_final.py <mode> <repeat> <subsample>` (modes core, extra, order, tuned, calib, leak, robust, full, timing), summaries by `scripts/summarise_final.py` (`results/final_<subsample>_{folds,summary}.csv`; paired Wilcoxon + Holm in two families: baselines vs main SP-SVM, design variants vs their reference). Data: clean set (Step 13), main subsample `clean_10k_seed0` (3,968 genes), same 15 gene-disjoint folds as `run_standard.py` (checked: RBF-SVM rows identical on all 15 folds). Python 3.12.1 / scikit-learn 1.6.0. The jobs ran six at a time, so `fit_s` in the fold files is inflated; times come from the separate `timing` run.

**Main SP-SVM** = 2 stages C | A+P, RBF stages, cross-fitting, pilot 2nd coordinate, missing indicators, d = 2, logistic final (pre-specified from the earlier nested partition choice).

| Method (main subsample) | BA (%) | ROC-AUC | Delta BA vs main (Holm p) |
|---|---|---|---|
| **SP-SVM main** | **94.62 +- 0.55** | **0.9880** | reference |
| SP-SVM, partition by nested CV (`std`) | 94.58 | 0.9880 | -0.04 (1.0) |
| SP-SVM, 1 stage | 94.59 | 0.9878 | -0.03 (1.0) |
| SP-SVM, 3 stages C, A, P | 94.32 | 0.9861 | -0.30 (0.012) |
| SP-SVM main, RBF final | 94.73 | 0.9648 | +0.12 (n.s.); AUC p = 0.002 |
| Linear SVM / logistic regression | 94.52 / 94.49 | 0.9877 | -0.09 / -0.13 (0.29) |
| RBF-SVM / nested C, gamma | 94.40 / 94.41 | 0.9843 / 0.9856 | -0.21 (0.017) / -0.20 (0.054) |
| One-shot 2D SVM projection + logistic | 94.49 | 0.9877 | -0.12 (0.29) |
| One-shot 2D + RBF | 94.51 | 0.9689 | -0.11 (0.29); AUC p = 0.001 |
| PLS-2 / LDA-1 / PCA-2 (+ RBF) | 93.49 / 93.97 / 92.19 | 0.968 / 0.968 / 0.956 | -1.13 / -0.65 / -2.43 (<= 0.002) |
| SVM-RFE 2 / 3 / 10 features | 91.38 / 92.57 / 94.30 | | -3.23 / -2.05 / -0.31 |
| Gaussian naive Bayes | 89.88 | 0.9568 | -4.73 |

- **Low-dimension baselines with a logistic final** (`extra`, added for a fair control): one-shot 2D 94.49 (= SP-SVM), PLS-2 93.33, LDA-1 93.92, PCA-2 92.34. **The one-shot 2D linear projection is as good as SP-SVM: the sequential build adds the stage-wise view, not accuracy.**
- **D1** linear stages (orth 2nd axis): -0.18 (p = 0.009) with 2 stages, -0.05 n.s. with 3. **D2** cross-fitting off: +0.07 / -0.06 n.s., AUC -0.0006 (p = 0.017) / -0.0008 (p = 0.002), half the fit time. **D3** six orders of 3 stages 94.14-94.44 (C, A, P 94.32); greedy chose P, A, C in 15/15 (94.44); random 94.41; reversed 2-stage A+P | C 94.53 (n.s.). **D4** residual (corr -0.01) -0.09, orth (corr 0.91) -0.05, both n.s.; AUC -0.0014 / -0.0006 (p = 0.002). **D5** no indicators -0.64 (p = 0.012) / -0.97 (3 stages, p = 0.002); skip missing group: 0 with 2 stages (A+P almost never missing as a whole), -1.03 with 3 stages, -1.65 without indicators. **D6** d = 3, 4: no change; C+A | P -0.20 n.s.; 6 stages -0.57 (p = 0.002).
- **Nested tuning** (`tuned`): RBF-SVM chose gamma = 0.01 in 14/15 folds, 94.41; LR 94.48, linear SVM 94.52; SP-SVM stage C x gamma: 94.57, C = 3 in 13/15.
- **Calibration** (`calib`): SP-SVM main Brier 0.0402, ECE 0.0135 (best); LR 0.0410 / 0.0141; RBF-SVM + Platt 0.0423 / 0.0181; SP-SVM RBF final + Platt on the out-of-fold map 0.0443 / 0.0163, AUC 0.9656 (the proposal's version: Platt cannot repair the ranking).
- **Leakage gap** (`leak`, random folds, optimistic): +0.10 (SP-SVM main), +0.12 / +0.14 (LR / linear), +0.38 (RBF-SVM).
- **Map** (`figures/final_map.png`, `results/final_map_stats.csv`, repeat 0 fold 0): stage 1 sign BA 82.5%, final 94.0%; 277 corrected, 53 broken; coordinate correlation 0.91 / 0.85; the logistic final weights the 2nd (linear) coordinate about 12x more than the stage score after scaling.
- **Robustness** (`robust`, main comparison only): three 10k subsamples disjoint from the main one and from each other (`clean_10k_seed{21,22,23}_disjoint`, Step 14) and the 30k subsample. Balanced accuracy LR / linear / RBF / **SP main** / 3 stages / 1 stage: #1 94.29 / 94.35 / 94.31 / **94.42** / 93.95 / 94.32; #2 94.72 / 94.75 / 94.77 / **94.90** / 94.32 / 94.76; #3 94.42 / 94.46 / 94.58 / **94.66** / 94.09 / 94.55; 30k 94.53 / 94.52 / 94.70 / **94.70** / 94.14 / 94.71. SP main is 0.00-0.21 above the RBF-SVM (significant only on the main subsample), 0.08-0.24 above the linear models (significant on 3 of 5), 0.30-0.58 above 3 stages (all 5); its ROC-AUC is above the RBF-SVM's on every data set (+0.0023 to +0.0046).
- **All 199,011 clean variants** (`full`, linear models, natural ratio): LR 93.91 (balanced weights 94.60), ROC-AUC 0.9870 (10k: 0.9877). More data does not help the linear models.
- **Timing** (`timing`, alone on the machine, fold 0, median of 3): SP main 4.94 s fit (108x linear SVM 0.046 s, 161x LR, 16x RBF-SVM 0.32 s); 3 stages 6.31 s; no cross-fitting 2.30 s; 1 stage 2.27 s; prediction of 2,000 variants 0.40 s (RBF 0.18 s).
- **Unit tests**: 29 pass (Python 3.11.9 env). **Optional LLM step**: `scripts/run_llm_explore.py` (dry run done: SP-SVM main scores 94.00% on the 200 chosen variants); not run, because no local model is installed and downloading one needs the author's approval.

**Deliverables built from these results.** Final report `docs/final_report/final_report.tex/.pdf` (elsarticle, 27 pages; tables by `scripts/make_final_tables.py`, figures by `scripts/figures_final.py`); final deck `docs/SPSVM_final_presentation.pptx` (15 slides; numbers from `docs/final_deck/numbers.json`; notes in `docs/final_presentation_notes.md`). Placeholders left for the author: the presentation date (17 or 24 Dec) in `docs/final_deck/build_final_deck.js` and the optional LLM appendix (`\TODO` in `docs/final_report/sections/06_appendix.tex`; filled later the same day, see the next entry).

## 22 Nov 2026: optional local language model (exploratory, not part of the method)

`scripts/run_llm_explore.py --api ollama --model qwen3.5:9b`; results in `results/llm_explore_summary.csv` (one row per setting), `results/llm_explore_qwen3.5_9b.csv` (per variant), reference `results/llm_explore_spsvm_reference.csv`; table `docs/final_report/tables/tab_llm.tex` (by `make_final_tables.py llm_table`), report Appendix D.

- **Setup.** Qwen 3.5, 9B (`qwen3.5:9b`, Ollama library, digest `d63f830f28d5...`, Apache 2.0), Ollama 0.40.16 installed with Homebrew on 22 Nov with the author's approval, run locally (M1 Pro, 16 GB). Ollama native `/api/chat`, `think: false`, temperature 0, at most 16 tokens, one-word system prompt. 200 variants (100 per class, seed 0) from the test part of repeat 0, fold 0 of `clean_10k_seed0`; SP-SVM main fitted on that fold's training part. No examples in the prompt, nothing trained.
- **Result** (balanced accuracy, 95% bootstrap interval over the 200 variants):
  - (a) identity (gene + protein change, circular by design): **75.5% [69.3, 81.2]**, sensitivity 68%, specificity 83%, 85 called pathogenic.
  - (b) evidence (29 annotation values, no identifier): **74.5% [69.4, 79.4]**, sensitivity 99%, specificity 50%, 149 called pathogenic.
  - SP-SVM main on the same variants: **94.0% [90.2, 97.0]**, sensitivity 96%, specificity 92%.
  - All 400 answers were "pathogenic" or "benign" (0 unparsed). Median time per prompt 0.7 s (a), 3.7 s (b).
- **Reading.** Without training, this small model is about 20 points below a trained classifier on the same variants; from the evidence it calls most variants pathogenic. One model, one prompt, 200 variants (about +-5 points): no statement about language models in general.

## 23 Nov 2026: many features without predictor scores, and automatic groups (Step 15)

Asked by the author: 100, 200 and 300 meaningful features that are not another model's output, and automatic grouping for the less obvious ones. Everything on the main subsample `clean_10k_seed0` and the same 15 gene-disjoint folds as the final benchmark (checked identical), Python 3.12.1 / scikit-learn 1.6.0, no tuning (C = 1, gamma = "scale"), median imputation in the training fold, per-source "absent" indicators as features (no per-column indicators).

- **Features** (`scripts/build_wide_features.py`, `results/wide_feature_catalogue.csv`, `results/wide_feature_audit.md`, data Step 15): 322 measured or curated annotations, none a predictor output (45 predictor families and all knowledge bases excluded): conservation 11, population frequency 158, substitution 70, protein annotation 60, regulatory/genomic context 23. Nested sets of 100/200/300 by a fixed, label-free priority order (tiers).
- **Automatic groups** (`src/spsvm/auto_groups.py`, estimator option `auto_group`): similarity = max(|rank correlation of values|, |correlation of missingness|); spectral clustering for a fixed number of groups, average-linkage tree cut at 0.5 otherwise; clusters < 5 columns merged into their most similar cluster; stage order by strength. Fitted inside `fit`, so on the training fold only. A direct tree cut into 5 groups gave one cluster of 249/300 columns (rare flags merge last), hence spectral. 12 new unit tests (`tests/test_auto_groups.py`), 27 more for substitution features, feature groups and baselines (`tests/test_features_and_baselines.py`); 68 pass.
- **Results** (`scripts/run_wide.py`, `scripts/summarise_wide.py` -> `results/wide_10k_seed0_{folds,summary,tests,groups_summary}.csv`; balanced accuracy %, mean over 15 folds, 100 / 200 / 300 features):

| Method | 100 | 200 | 300 | ROC-AUC 300 |
|---|---|---|---|---|
| Logistic regression | 92.65 | 92.64 | 92.87 | 0.9780 |
| Linear SVM | 92.64 | 92.67 | 92.89 | 0.9780 |
| RBF-SVM | 92.07 | 92.27 | 92.34 | 0.9742 |
| PCA-2 / PLS-2 + logistic | 89.73 / 90.31 | 89.36 / 90.44 | 88.51 / 90.34 | 0.954 / 0.968 |
| One-shot 2D + logistic | 92.69 | 92.75 | 92.92 | 0.9782 |
| SP-SVM 1 stage | 92.68 | 92.61 | 92.90 | 0.9782 |
| SP-SVM 5 domain groups | 92.57 | 92.68 | 92.83 | 0.9772 |
| SP-SVM 2 automatic groups | 92.60 | 92.65 | **93.05** | **0.9789** |
| SP-SVM 5 automatic groups | 92.50 | 92.60 | 92.73 | 0.9764 |
| SP-SVM automatic, similarity cut (10 / 18 / 20 stages) | 92.33 | 92.64 | 92.85 | 0.9768 |
| SP-SVM hybrid (C, A fixed + 3 automatic) | 92.55 | 92.66 | 92.86 | 0.9776 |
| *29 features with predictors:* SP-SVM main / LR / RBF | 94.62 / 94.49 / 94.40 | | | 0.9880 / 0.9877 / 0.9843 |

- Every SP-SVM is level with logistic regression in balanced accuracy at every size (Holm n.s.); every SP-SVM is above the RBF-SVM by 0.26-0.70 (Holm p <= 0.009, except the similarity cut at 100: p = 0.064). At 300 the 2-automatic-group SP-SVM is the only model that ranks better than LR (ROC-AUC +0.0010, Holm p = 0.009); 5 automatic groups and the similarity cut rank slightly worse (-0.0016, p = 0.012; -0.0012, p = 0.009). (Holm p values with the sweep variants sp_auto3/sp_auto8 in the k = 300 families.)
- 100 -> 300 features: +0.22 to +0.53 for full models and SP-SVM, none significant after Holm (min p = 0.058); PCA-2 -1.22 (p = 0.003).
- Without predictors every model is 1.6-1.9 points (RBF 2.3) below the main SP-SVM on the 29 features with predictors (Holm p < 0.001).
- Automatic groups recover the families more with more features (ARI with the 5 families: 2 groups 0.18 / 0.39 / 0.52; 5 groups 0.43 / 0.62 / 0.74; similarity cut 0.35 / 0.49 / 0.69) and are stable across folds (ARI 0.83-0.97; 0.67 for the similarity cut at 100). With 2 groups at 300 the split is population frequency (130 of 133) vs everything else. 5 groups at 300: stage 1 = all conservation + 8 "absent from source" indicators + protein-domain/membrane flags; then population, two substitution stages, protein annotation + regulatory context.
- Figures: `figures/final_wide_results.png`, `figures/final_wide_groups.png` (`scripts/figures_wide.py`). Report: Sections 2.6, 3.4, 4.9.

- **Follow-ups** (`results/wide_10k_seed0_k300_r*_sweep.csv`, `..._k300p_r*_pred.csv`, `results/wide_10k_seed21_disjoint_*`; table `tab_wide_extra.tex`):
  - (a) Number of automatic groups at 300: 1 / 2 / 3 / 5 / 8 / ~20 stages: 92.90 / 93.05 / 92.79 / 92.73 / 92.95 / 92.85, none different from LR. Stability ARI 0.97 / 0.95 / 0.94 for 2 / 3 / 5 groups, 0.68 for 8; ARI with the families highest for 3 groups (0.77).
  - (b) 300 + the 8 protein predictors (308): every method +1.8 to +2.0 (Holm p < 0.001) -> 94.31 (RBF) to 94.86 (5 domain groups + predictors). Level with the main SP-SVM on 29 features in balanced accuracy (-0.30 to +0.24, n.s.), ROC-AUC slightly lower (-0.0011 to -0.0039, Holm p <= 0.011): the 279 additional annotations add nothing once the predictors are in.
  - (c) Second subsample `clean_10k_seed21_disjoint`, 300 features: LR 92.45, RBF-SVM 92.60, one-shot 92.47, SP-SVM 92.26-92.56, all level with LR. **The SP-SVM advantage over the RBF-SVM does not replicate** (SP - RBF -0.05 to -0.34, n.s.). Replicates: 2 automatic groups rank best (ROC-AUC +0.0018 over LR, Holm p = 0.003); 29 features with predictors 1.8-2.2 higher (94.42).

## 24 Nov 2026: Step 16: RBF-SVM and SP-SVM on all 199,011 clean variants (all 60 jobs done)

- **Why.** Until now only the linear models were run on all variants (`results/final_v2_full_*`; LR / linear SVM with balanced class weights 94.60 / 94.61%, ROC-AUC 0.9870). The kernel methods were not, on an extrapolated cost of about 45 min per SP-SVM fit.
- **Design.** Same data (`clean_v2`, natural class ratio, 30% pathogenic), the same 15 gene-disjoint folds, the same methods as on the subsamples (C = 1, gamma = "scale", median imputation + indicators, main SP-SVM C | A+P with logistic final). Each with and without `class_weight="balanced"`: new estimator option (`src/spsvm/estimator.py`), passed to every stage SVM, linear-SVM direction and the final classifier; on a balanced subsample it changes nothing, so the balanced versions are the subsample methods carried over to the natural ratio. Tests: 71 pass (3 new: the weight reaches every model, raises minority recall, defaults leave the model unchanged).
- **Cost** (`results/fullk_timing_*`, part of the training fold of repeat 0 fold 0, 7 processes in parallel): RBF-SVM fit 0.8 / 3.8 / 15.3 s at 10k / 20k / 40k (about n^2); SP-SVM 12.3 / 41.6 / 158.1 s. One full RBF-SVM fold (162,638 training variants) took 5.2 min alone on the Mac (fit 206 s, predict 105 s, 19,813 support vectors; `results/macref_fullk_rbf_svm_balanced_r0_f0.csv`), so the earlier 45-min estimate was too high for the RBF-SVM; an SP-SVM fold is about 40-60 min.
- **Local run stopped.** 60 jobs, six in parallel on the Mac (16 GB): heavy swapping (8.8 GB swap, jobs at about 65% CPU), no fold finished after 1 h; stopped by the author.
- **Colab run.** `scripts/make_colab_bundle.py` -> `colab/spsvm_full_kernel/` (git-ignored, 14 MB): the 199,011 x 29 feature matrix exactly as `run_final.load("v2")` builds it, labels, integer gene codes (sorted like the symbols, so StratifiedGroupKFold gives the same folds; checked for the 3 repeats), the Mac outer fold assignments, the estimator, `scripts/colab/fullk_worker.py` (one job; same computation as `run_full_kernel.py`) and `colab_runner.py` (checksums, fold rebuild, 10k check against the Mac, parallel jobs with resume), and the notebook. Checks on the Mac copy: folds identical, 10k check identical (same support vectors, BA/AUC to 1e-16), resume works, one full fold end to end. Running on a Colab CPU runtime with 51 GB, scikit-learn 1.6.0 installed there.
- **First data point (one fold only, not a result).** Repeat 0 fold 0: RBF-SVM balanced 94.88% BA, ROC-AUC 0.9807; LR balanced on the same fold 94.69%, 0.9865.
- **Colab environment and checks** (`check_*.csv` on Drive; values copied here). x86_64, 8 vCPUs, 51 GB, Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, pandas 2.2.3, scikit-learn 1.6.0. Outer folds rebuilt on Colab: identical for the 3 repeats. 10k check: RBF-SVM identical to the Mac (1,661 SVs, BA diff 0, AUC diff 1e-16); SP-SVM same BA (diff 1e-16), 5,577 SVs against 5,578 on the Mac (stage 2: 1,596 against 1,597), AUC diff 9.1e-07; attributed to the different CPU and libraries, negligible. Full fold: Colab `results/fullk_rbf_svm_balanced_r0_f0.csv` against the Mac `results/macref_fullk_rbf_svm_balanced_r0_f0.csv`: same BA (0.948845255362), same 19,813 SVs, ROC-AUC 0.98067312 against 0.98067298 (1.4e-7).
- **Run.** Started 01:22 UTC (24 Nov), 8 jobs in parallel, results copied from Drive into `results/fullk_<method>_r<rep>_f<fold>.csv` with the Drive connector (files checked: one row, known method/repeat/fold, metrics in (0, 1]). Balanced jobs done at 07:01 UTC (5.6 h for 30 jobs). Per fold on Colab with 8 in parallel: SP-SVM fit 9,146 s mean (8,406-10,520), predict 455 s, 79,814 SVs (stage 1 60,483, stage 2 19,331); RBF-SVM fit 527 s (469-589), predict 147 s, 19,376 SVs. The Mac fold alone took 206 s to fit, so Colab with 8 jobs is about 2.5 times slower per job.
- **Result, balanced class weights** (`python scripts/summarise_full_kernel.py` -> `results/fullk_summary.csv`, `results/fullk_tests.csv`, `results/fullk_folds.csv`; all 15 folds; Wilcoxon, Holm within the family per metric):

  | method (balanced) | BA % | ROC-AUC | MCC | macro-F1 |
  |---|---|---|---|---|
  | SP-SVM main | 94.84 ± 0.60 | 0.9877 | 0.878 | 0.9385 |
  | RBF-SVM | 94.79 ± 0.65 | 0.9800 | 0.877 | 0.9375 |
  | linear SVM | 94.61 ± 0.66 | 0.9870 | 0.874 | 0.9365 |
  | logistic regression | 94.60 ± 0.66 | 0.9870 | 0.874 | 0.9361 |

  SP-SVM vs LR: BA +0.24 (15/15 folds, Holm p = 0.0002), AUC +0.0007 (15/15, 0.0002), MCC +0.0047 (15/15, 0.0002); vs linear SVM the same (+0.24, 15/15). SP-SVM vs RBF-SVM: BA +0.05 (6/15, p = 0.76, n.s.), AUC +0.0076 (15/15, 0.0002), MCC +0.0018 (11/15, 0.12). RBF-SVM vs LR: BA +0.19 (14/15, 0.017), AUC −0.0070 (0/15, 0.0002). Coordinate correlation 0.80 (0.77-0.81; 0.85 on the main subsample).
  Reading: with 20 times more training data both kernel methods gain about 0.2 points over the linear models (main subsample: SP − LR +0.13, RBF − LR −0.08; 30k: RBF level with SP already). SP-SVM stays above the linear models and is level with the RBF-SVM in BA, with a clearly better ranking.
- **Report.** Updated with the balanced results: abstract, intro bullet, Section 3 further checks (ii) and implementation (Colab environment and checks), Section 4 "All clean variants" paragraph and `tab:full` (kernel rows from `fullk_summary.csv`), Section 5 first paragraph, cost paragraph, threats (software version), conclusion. The unweighted kernel runs (`sp_main`, `rbf_svm`, 30 jobs) were still running at that point.
- **Unweighted run.** All 60 jobs done at 11:09 UTC, 9.8 h after the start, no failures (the notebook tab was closed during the run; the runtime kept running). Per fold on Colab with 8 in parallel: SP-SVM fit 6,852 s mean (5,987-7,710), predict 418 s, 75,924 SVs (stage 1 57,856, stage 2 18,069); RBF-SVM fit 418 s (355-557), predict 139 s, 18,160 SVs. For most of this phase 7 SP-SVM jobs ran next to one RBF-SVM job at a time.
- **Result, no class weights** (same files; all 15 folds; family "unweighted" in `results/fullk_tests.csv`):

  | method (no weights) | BA % | ROC-AUC | MCC | macro-F1 |
  |---|---|---|---|---|
  | RBF-SVM | 94.27 ± 0.67 | 0.9803 | 0.885 | 0.9426 |
  | SP-SVM main | 94.14 ± 0.67 | 0.9875 | 0.885 | 0.9423 |
  | logistic regression | 93.91 ± 0.71 | 0.9870 | 0.880 | 0.9398 |
  | linear SVM | 93.85 ± 0.69 | 0.9869 | 0.879 | 0.9397 |

  SP-SVM vs RBF-SVM: BA −0.14 (SP better on 3/15 folds, Holm p = 0.022), AUC +0.0071 (15/15, 0.0002), MCC −0.0005 (4/15, 0.42, n.s.). SP-SVM vs LR: BA +0.22 (15/15, 0.0002), AUC +0.0005 (15/15, 0.0002), MCC +0.0049 (15/15, 0.0002); vs linear SVM +0.28 (15/15). RBF-SVM vs LR: BA +0.36 (14/15, 0.0012), AUC −0.0066 (0/15, 0.0002). Coordinate correlation 0.79 (0.76-0.81).
  Loss of BA without weights (balanced − unweighted): LR 0.69, linear SVM 0.75, SP-SVM 0.71, RBF-SVM 0.52 points; ROC-AUC changes by at most 0.0003 for any method. MCC is higher without weights for every method (MCC is not prior-invariant).
  Reading: the weights matter for the default threshold, not for the ranking. Without them the RBF-SVM loses less and is 0.14 points above SP-SVM in BA; SP-SVM still beats the linear models on every fold and keeps the best ROC-AUC. The balanced comparison remains the main one (it matches the balanced subsamples); the "never below a baseline" claim of the report now says "with balanced class weights".
- **Report (unweighted).** `tab_full.tex` regenerated (kernel rows in both blocks); Section 4 "All clean variants" paragraph (unweighted sentence, fit times with and without weights); abstract, Section 5 first paragraph, cost paragraph (all 60 fits 9.8 h) and conclusion qualified to "with balanced class weights" plus the unweighted result. PDF rebuilt (36 pages). `docs/final_deck/numbers.json` unchanged.
- **Other.** ClinVar release: most likely the release of 19 Oct 2026 (author's recollection, not verified); recorded in `EXTRACTION.md`, report Section 2.1, `CLAUDE.md`. Report table `tab_full.tex` now has two blocks (no weights / balanced weights) and takes the kernel rows from `results/fullk_summary.csv` when present.

## 24 Nov 2026: Step 17: decision thresholds without class weights (done)

- **Question.** Without class weights the RBF-SVM is 0.14 points above SP-SVM in BA (Step 16), while SP-SVM ranks better (ROC-AUC 0.9875 vs 0.9803) and the weights hardly change any ROC-AUC. The report reads this as a default-threshold effect; Step 17 measures it. Step 16 saved no per-variant scores, so the 30 unweighted kernel fits are repeated with the same seeds (the same fits), this time saving scores.
- **Rules** (`src/spsvm/thresholds.py`, 10 unit tests; 81 tests in all). Score > t. `default`: t = 0 (predict()). `prior`: Platt sigmoid fitted to out-of-fold training scores, pathogenic if p > the training share of pathogenic variants (the BA-optimal rule for calibrated probabilities). `ba_max_train`: the threshold with the best BA on the out-of-fold training scores. `oracle_test`: the best threshold on the test fold itself, an upper bound only (it uses the test labels). The first three use no test label.
- **Out-of-fold training scores.** SP-SVM: the final classifier's decision value on the cross-fitted map z_T it was trained on (`keep_stage_z`; no extra fit). RBF-SVM, LR, linear SVM: 5-fold gene-grouped CV inside the training fold, StratifiedGroupKFold(5, shuffle, random_state=repeat) on the training genes (the folds of SP-SVM's cross-fitting); the same construction as `CalibratedClassifierCV(ensemble=False)`. Five extra RBF fits per fold (about 3 times the fit time).
- **Code.** `scripts/colab/fullk_worker.py` new commands `scores` (one fold: npz with test scores and out-of-fold training scores, then `thr_<method>_r<rep>_f<fold>.csv` with the metrics and the difference to the Step 16 fit of that fold) and `smoke` (the same on the 10k part of the Step 16 check); `run` and `check` unchanged. `colab_runner.py`: jobs with two result files (the CSV, copied last, marks completion), `score_cmds`, `smoke_cmds`, `threshold_preview`. `scripts/make_colab_bundle.py thresholds` -> `colab/spsvm_thresholds/` (git-ignored, 14 MB; same data file as Step 16, plus `spsvm/thresholds.py`, `expected_step16.json`, `expected_smoke.json` from a Mac run while building, notebook `run_thresholds_colab.ipynb`). `scripts/run_thresholds_linear.py`: LR and linear SVM on the laptop, same format. `scripts/summarise_thresholds.py` -> `results/thr_folds.csv`, `thr_summary.csv`, `thr_tests.csv`, `thr_scores_manifest.csv`. Score files go to `results/scores/` (git-ignored, about 2 MB per fold; checksums in the manifest).
- **Mac smoke (10k part of repeat 0 fold 0, no weights).** SP-SVM 5,386 SVs, BA 0.93593, AUC 0.98698, OOF AUC 0.98548, fit 7.8 s; RBF-SVM 1,553 SVs, BA 0.93880, AUC 0.98280, OOF AUC 0.97800, fit 0.5 s + 2.9 s for the out-of-fold scores (`expected_smoke.json`).
- **Mac end-to-end check (one full fold, not committed).** `fullk_worker.py scores rbf_svm 0 0` on the Mac (scratch copy of the bundle): same BA as the Step 16 Colab fold (0.944603), ROC-AUC 0.981253 against 0.981254, 18,522 SVs against 18,519 (CPU type, as in Step 16); fit 195 s, out-of-fold scores 637 s, OOF AUC 0.9808. Thresholds on this fold: default 94.46%, prior 94.84%, ba_max_train 94.91%, oracle 95.00%; RBF-SVM with balanced weights on the same fold 94.88%. A Colab RBF job should take about 40 min with 8 in parallel, an SP-SVM job about 2 h as in Step 16; 30 jobs about 5 h.
- **Colab run (24 Nov, 17:45-22:55 UTC, 5.2 h, 8 jobs in parallel; all 30 jobs done).** The bundle code is identical, file by file, to commit 6923165 (the manifest checksums match the bundle files; the result files say `e83eea6+uncommitted` because the bundle was built before that commit). Smoke: RBF-SVM identical to the Mac, SP-SVM same SVs, BA +0.00017. **All 30 folds identical to Step 16** (same numbers of support vectors, BA and ROC-AUC differences at most 1.1e-16). SP-SVM fit 1.9 h per fold on average (its out-of-fold scores cost nothing); RBF-SVM fit 6.8 min plus 24 min for the out-of-fold scores (mean OOF ROC-AUC 0.9805, SP-SVM 0.9878). Fetched from Drive with the connector: `results/thr_{sp_main,rbf_svm}_r<rep>_f<fold>.csv` and 30 score files in `results/scores/` (checked: all six arrays present, train and test indices disjoint, sizes as in the CSV, BA at t = 0 from the scores equal to the CSV to 1.1e-16; checksums in `results/thr_scores_manifest.csv`).
- **Results, all 15 folds, four methods** (`python scripts/summarise_thresholds.py` -> `results/thr_folds.csv`, `thr_summary.csv`, `thr_tests.csv`). The default threshold reproduces Step 16 and `final_v2_full` for every method (BA difference at most 1.1e-16). BA %, mean over the 15 folds (sd 0.6-0.7 for every cell):

  | method (no weights) | default | prior | ba_max_train | oracle_test (upper bound) | balanced weights, default (Step 16) |
  |---|---|---|---|---|---|
  | SP-SVM (main) | 94.14 | **94.78** | **94.81** | 94.86 | 94.84 |
  | RBF-SVM | 94.27 | 94.69 | **94.83** | 94.90 | 94.79 |
  | logistic regression | 93.91 | 94.60 | 94.60 | 94.65 | 94.60 |
  | linear SVM | 93.85 | 94.60 | 94.60 | 94.65 | 94.61 |

  - *SP-SVM against the RBF-SVM* (same rule for both): default −0.14 (SP-SVM better on 3/15 folds, Holm p = 0.022); prior **+0.09** (10/15, Holm p = 0.27); ba_max_train **−0.02** (6/15, p = 0.72); oracle −0.04 (5/15, raw p = 0.36).
  - *Against logistic regression:* SP-SVM +0.22 / +0.19 / +0.21 (default / prior / ba_max_train; 15/15 folds each, Holm p = 0.0002); RBF-SVM +0.36 (14/15, p = 0.001) / +0.09 (9/15, p = 0.30) / +0.23 (14/15, p = 0.0004).
  - *Gain over the default threshold* (prior / ba_max_train; 15/15 folds, Holm p = 0.0002 each): SP-SVM +0.65 / +0.67, RBF-SVM +0.42 / +0.55, LR +0.69 / +0.69, linear SVM +0.75 / +0.75.
  - *Prior rule against balanced class weights at the default threshold:* SP-SVM −0.06 (prior better on 2/15 folds, Holm p = 0.013), RBF-SVM −0.11 (2/15, Holm p = 0.11), LR −0.01 (8/15, p = 0.60), linear SVM −0.01 (4/15, p = 0.42).
  - *Left to the best possible threshold:* default 0.63-0.80 points; prior 0.05-0.08 (LR, linear SVM, SP-SVM) but 0.21 for the RBF-SVM; ba_max_train 0.05-0.08 for all four.
  - *Share predicted pathogenic* (test share 0.30): 0.30 at the default for all; prior SP-SVM 0.319, RBF-SVM 0.314, LR 0.325, linear SVM 0.323; ba_max_train 0.324-0.326; oracle 0.326-0.327.
  - *Other metrics:* ROC-AUC is unchanged by any threshold (SP-SVM 0.9875, LR 0.9870, linear SVM 0.9869, RBF-SVM 0.9803). MCC and macro-F1 fall slightly where BA rises (SP-SVM MCC 0.8846 -> 0.8816 and macro-F1 0.9423 -> 0.9404 with the prior rule): with 30% pathogenic variants the BA-optimal threshold calls more variants pathogenic than the MCC- or F1-optimal one.
- **Reading.**
  - *The unweighted lead of the RBF-SVM (0.14 points) is a default-threshold effect.* With either threshold chosen on the training fold alone, SP-SVM and the RBF-SVM are level (+0.09 and −0.02, n.s.), and so they are at the best possible threshold (−0.04). This confirms the explanation given in the report (Section 4, "All clean variants") with a direct test.
  - *SP-SVM stays above the linear models under every rule* (+0.19 to +0.22, 15/15 folds). The RBF-SVM does with ba_max_train (+0.23) but not with the prior rule (+0.09, n.s.).
  - *The prior rule suits the RBF-SVM less* (0.21 points left to the oracle, against 0.05-0.08 for the other three; it moves the share of pathogenic calls only to 0.314). Possible reasons, not tested: the RBF score is not sigmoid-shaped near the threshold, whereas LR and SP-SVM (logistic final) produce logits, so a Platt sigmoid fits them by construction; and the RBF out-of-fold scores come from five inner models fitted on 80% of the training fold, not from the model that scores the test fold, while SP-SVM's come from its own final classifier.
  - *Class weights and thresholds are equivalent for the linear models (−0.01), not quite for the kernel methods* (SP-SVM −0.06, p = 0.013; RBF-SVM −0.11, n.s.). The weights change the kernel fits themselves (SP-SVM 77-84k support vectors with weights against 73-80k without; RBF-SVM 18-21k against 17-19k), not only where the threshold lies. The balanced-weight results remain the main all-variant comparison of the report.
  - *SP-SVM's higher ROC-AUC (0.9875 against 0.9803) does not give it a higher BA even at the best threshold* (94.86 against 94.90). The best BA is the highest point of (TPR + TNR) / 2 on the ROC curve, so the two curves are about level at their BA-optimal points; the ROC-AUC difference comes from other parts of the curve.
- **In the final report (25 Nov).** Section 3.6 "Further checks" (ii) defines the two rules and the out-of-fold scores; a new results paragraph "Thresholds without class weights" follows "All clean variants" (Section 4, numbers as above, from `results/thr_summary.csv` and `results/thr_tests.csv`); one clause each in the abstract, the discussion ("A 2D map costs no accuracy") and the conclusion; Section 3.7 notes the Colab re-run (30 fits identical to Step 16) and the threshold tests (unit-test count 71 -> 94); the scripts table in Appendix C lists `run_thresholds_linear.py` and `summarise_thresholds.py`. PDF rebuilt with tectonic: 36 pages, no undefined references. Table 14 (`tab_full`) unchanged.

## 24 Nov 2026: Step 18: how to split the 29 features into stages (grouping study)

- **Question** (asked by the author): can a rule that sees only the training fold choose the stage groups, with the group size or number set by the user, and does the rule matter? Until now the 29 features used hand-made families (main C | A+P, chosen by nested CV among six candidate partitions); automatic groups were only used on the 322 wide features (Step 15).
- **Code.** `src/spsvm/auto_groups.py`: similarity `kind` = "both" (Step 15 rule: max of |rank correlation| and |missingness correlation|), "values", "missing", or the new supervised "interaction" (score statistic of the product z_i z_j against an additive logistic model on all columns + missing indicators: a stage passes two numbers on, so a pair whose evidence is joint loses it when split); `group_size` (user input: at most s columns per group, ceil(p / s) groups; members of an oversized group move to the most similar group with room; min_size merges respect the cap). Estimator keys `auto_group["similarity"]`, `auto_group["group_size"]`; defaults unchanged (checked by a test). 13 new tests (planted interactions recovered, cap respected for sizes 1-12, each kind uses its own signal); 94 pass.
- **Runner.** `scripts/run_grouping.py <repeat> [--sub] [--n-groups ...] [--group-size ...] [--similarity ...] [--random n] [--folds ...]` (sizes and numbers are user input; defaults k = 2, 3 and size 10, 15, all four kinds, 5 random draws); `scripts/summarise_grouping.py <sub>` -> `results/grouping_<sub>_{folds,summary,tests}.csv`. Variants: sp_main (C | A+P), sp_3stage (C | A | P), sp_1stage, LR; auto_<kind>_k<k>, auto_<kind>_size<s>; chunks_size<s> (consecutive columns, the pilot's "stages of 10"); random_k<k> / random_size<s> (random partitions of the same shape in random order, the null baseline). Same folds and SP-SVM settings as the final benchmark: sp_main, sp_3stage, sp_1stage and LR reproduce `final_<sub>_*` exactly (BA difference 0, 60 fold rows per subsample). Main subsample `clean_10k_seed0` and replicate `clean_10k_seed21_disjoint`, 15 folds each, 6 processes, about 1 h. Fit 4-6 s per automatic SP-SVM (similarity included), as the hand-made ones.
- **Result** (BA %, mean of 15 folds; main / replicate):

  | variant | partition found (most frequent) | main | replicate |
  |---|---|---|---|
  | sp_main C \| A+P | A12 P8 \| C9 | 94.62 | 94.42 |
  | sp_1stage | all 29 | 94.59 | 94.32 |
  | logistic regression | | 94.49 | 94.29 |
  | random, 2 groups / 3 groups (5 draws per fold) | | 94.50 / 94.51 | 94.31 / 94.31 |
  | auto both or values, k = 2 | A12 \| C9 P8 | 94.39 | 94.07 |
  | auto missing, k = 2 | A12 P1 \| C9 P7 | 94.40 | 94.33 |
  | auto interaction, k = 2 | unstable (A12 P3 \| C9 P5 on main) | 94.48 | 94.32 |
  | auto both, size <= 10 | A10 \| C2 P8 \| C7 A2 | 94.33 | 94.39 |
  | auto values, size <= 10 | A10 \| C1 A1 P8 \| C8 A1 | 94.40 | 94.44 |
  | auto interaction, size <= 10 | unstable | 94.51 | 94.39 |
  | chunks of 10 / 15 | C9 A1 \| A10 \| A1 P8 / C9 A6 \| A6 P8 | 94.47 / 94.58 | 94.16 / 94.19 |
  | sp_3stage C \| A \| P | | 94.32 | 93.95 |

  Against sp_main: no variant is better on either subsample (best: auto values size <= 10 on the replicate, +0.02, n.s.); worse after Holm: sp_3stage on both (−0.30, p = 0.011; −0.47, p = 0.002), and on the replicate auto both k3 (−0.31, p = 0.014), auto values k3 (−0.32, p = 0.019), chunks of 15 (−0.23, p = 0.007). ROC-AUC: sp_main ranks best; 20 (main) and 13 (replicate) of the 25 other variants are below it after Holm, by 0.0003-0.0020. Against random partitions of the same shape: no rule differs on either subsample (all Holm p >= 0.085, differences −0.36 to +0.16); sp_main is above random 2-group partitions on 10/15 folds on both (+0.11, n.s.).
  Partitions: no automatic rule ever finds C | A+P (0 of 15 folds for every rule). The correlation rules put the protein predictors with conservation (A12 | C9 P8; ARI with the families 0.65, stability 1.00): the predictors are built from conservation, so they correlate with it. Missingness gives nearly the same split. The interaction rule is unstable (stability ARI 0.28-0.40 with three groups, 0.35-0.96 with two): the pairwise interactions on these features are weak, as the small gap between the linear models and the RBF-SVM (0.1 points) suggests.
  Reading: on the 29 features the grouping rule and the group size hardly matter for accuracy: random partitions are as accurate as any rule, every 2-group and most 3-group partitions are within 0.3 points of C | A+P. The two consistent losses (C | A | P on both subsamples, and on the replicate the 3-group rules that isolate allele frequency) both put allele frequency in a stage without the predictors; the hand-made C | A+P keeps them together and ranks best. So the choice of groups is a question of what the map should show, not of accuracy, and the hand-made families remain the main design. No full-data (Colab) run is needed: no rule finds a better partition.
- **Wide features (300, no predictor scores).** `run_grouping.py --wide 300` (Step 15 settings: no per-column indicators, automatic clusters below 5 columns merged; reference = the five domains in the Step 15 order; k = 2, 3, 5, caps 50 and 100, 3 random draws per shape) and `summarise_grouping.py <sub> --wide 300` -> `results/grouping_<sub>_k300_*`. Rows that Step 15 had (LR, sp_domain, sp_1stage, sp_auto2/3/5 = auto_both_k2/3/5) reproduce it exactly (90 and 75 fold rows, BA difference 0). 2.3 h with 6 processes (about 24 s per SP-SVM fit while 6 ran).
  - BA: every SP-SVM variant is within 92.72-93.05% on the main subsample and 92.28-92.70% on the replicate; none differs from LR after Holm on either (LR 92.87 / 92.45); none differs from the random partitions of the same shape (all Holm p >= 0.12). Best on the main subsample: auto both k2 (93.05, the Step 15 result; +0.22 over the five domains, n.s.); on the replicate: auto missing k5 (92.70), auto interaction size <= 50 and <= 100 (92.69, 92.67). On the replicate the five domains are the lowest (92.30) and three rules are above them after Holm (auto missing k5 +0.41, p = 0.005; auto interaction size <= 100 +0.37, p = 0.032; auto interaction k3 +0.21, p = 0.032); on the main subsample nothing differs from the five domains.
  - ROC-AUC: the family-like splits rank lowest among the SP-SVMs (lowest: five correlation groups, auto both k5, 0.9764 / 0.9733; next: the five domains, 0.9772 / 0.9738; corrected 25 Nov, the first version said the domains were lowest). 11 (main) and 14 (replicate) other variants rank higher after Holm, by 0.0008-0.0023, random partitions among them. Above LR after Holm: on the main subsample auto both k2 and auto values k2 (+0.0010, +0.0011); on the replicate 13 variants (+0.0014 to +0.0022), including random partitions (random size <= 50: +0.0022, p = 0.004). So on the wide set, stages that mix the families rank at least as well as stages sorted by family.
  - Partitions: the correlation rules recover the population block (Pop 113-130 of 136 in one stage with 2 groups; stability 0.97-0.99); with more groups or a size cap they split further and are less stable (cap 50: 0.49-0.76). Missingness alone is unstable with 2-3 groups (0.30-0.56). The interaction rule ignores the families (ARI with the domains 0.03-0.07), is unstable (0.21-0.60) and is as accurate as random partitions. The size caps change nothing systematic.
  - Reading: the same as with the 29 features. How the features are split hardly matters for accuracy; a random split of the same shape is as good as any rule, and all are level with LR. If anything, splitting the 300 annotations by domain is the one choice that ranks slightly worse; mixed stages behave like a small random-subspace ensemble. The rules are useful for building a readable map automatically (the correlation rules give stable, family-like groups), not for accuracy.

- **In the final report (25 Nov).** Section 3.4 "Rules of the grouping study" (the four similarities, the interaction statistic, the size cap); Section 4.10 "How to split the features into stages" with Table `tab_grouping` (generated by `scripts/make_final_tables.py grouping_table` from `results/grouping_10k_seed0_*` and `results/grouping_10k_seed21_disjoint_*`) and a paragraph on the 300 features; a sentence each in the abstract, intro (contributions), discussion and conclusion; unit-test description and the scripts table updated. Wording checked against the CSVs: the automatic partitions are at most 0.36 below C | A+P; the interaction rule's stability is 0.28-0.40 with three groups, 0.95 / 0.35 with two (main / replicate); on the 300 features some rules are above the five domains on the replicate, so the "no rule beats the hand-made partition" claim is stated for the 29 features only. PDF 38 pages.

## 25 Nov 2026: progress report, final report and full deck

- **Progress report** for the 26 Nov submission: `docs/progress_report/progress_report.tex` -> `SPSVM_progress_report.pdf` (9 pages, elsarticle 3p). Condensed from the final report; every number from `results/final_*`, `fullk_*`, `thr_*`, `wide_*`, `grouping_*`. Replaces the 5-page version of 22 Nov (git history).
- **Progress report, version 2** (asked by Doruk, for submission): `progress_report_v2.tex` -> `SPSVM_progress_report_v2.pdf` (10 pages). Results limited to the main 10k subsample (`results/final_*` core, order, tuned, calib, leak, timing); the robustness subsamples, all 199,011 variants, thresholds, wide features, grouping and the LLM test appear as future directions; no reference to the final report being ready; name block with student number and email, no affiliation; the rules around the abstract removed (`\patchcmd` on the elsarticle title box).
- **Progress report, version 3** (asked by Doruk): `progress_report_v3.tex` -> `SPSVM_progress_report_v3.pdf`, version 2 shortened to 6 pages in total: cleaning funnel in the text, the main-results and ablation figures dropped (their tables kept), data and protocol in one section, a shorter progress table, discussion and future directions in one section, references in footnote size.
- **Progress report, version 4** (asked by Doruk): `progress_report_v4.tex` -> `SPSVM_progress_report_v4.pdf`, 7 pages in total: version 3 with the cleaning table (Table 1) and the D1-D6 fold-difference figure added back.
- **Progress report, version 5** (asked by Doruk, with an outside review to check): `progress_report_v5.tex` -> `SPSVM_progress_report_v5.pdf`, 8 pages: version 4 plus the main-results figure and the fuller future directions of version 2. Review points checked:
  - *True, added:* the main design was fixed on an earlier subsample (572 shared variants), so the fully nested partition choice on the main subsample is now reported (94.58%, ROC-AUC 0.9880, +0.17 over the RBF-SVM, Holm p = 0.032; `results/std_10k_seed0_summary.csv`, row `nested_partition_choice`); the main design is not more accurate than one stage, the one-shot projection or an RBF final in BA; Wilcoxon p-values over overlapping folds are descriptive; models are unweighted; calibration holds at 50% prevalence only; labels partly rest on the same evidence as the features (ACMG/AMP BA1, BS1, PM2, PP3, BP4).
  - *Not true:* the reported typos (missing x, gamma shown as y, A for Delta, +1.03 for D5 skip, reference brackets, garbled Figure 1 text) are artefacts of the reviewer's text extraction: the PDF text layer reads correctly, and D5 skip (3 stages) is -1.03 (`results/final_10k_seed0_summary.csv`, `d5_3stage_skip_group`, diff -0.0103, Holm p = 0.002). The figures have no overlapping labels (the small notes under the axes are tight but separate).
  - *Own review before submission (25 Nov):* every number checked against `results/final_10k_seed0_summary.csv`, `_calib_summary.csv`, `_timing_summary.csv`, `final_map_stats.csv` and `std_10k_seed0_summary.csv` (all match). Wording fixed where it claimed more than the numbers: low-dimensional representations lose 0.6 (PLS-3 + RBF-SVM, -0.57) to 3.2 points, not 0.7 to 3.2; the one-shot projections (2D and 3D) are as good, not only the 2D one; calibration is best among the six models compared, not all methods; skipping a missing group loses 1.03 points with three stages but nothing in the main design (-0.02); tuned settings are nested while the main design was fixed in advance; the missingness shares refer to the main subsample; the main-results figure shows the main methods, not every method. Still 8 pages.
  - *Then (asked by Doruk):* no build date in the footer (`\date{}`); the data text now says that some rules only make sure of what the download filters should guarantee (R4 removes 33 variants without a review star that the star filter let through). Still 8 pages.
- **Final report**: Step 17 (thresholds) and Step 18 (grouping study, Section 4.10, `tables/tab_grouping.tex`) added; 38 pages.
- **Deck** `docs/SPSVM_final_presentation.pptx`, full version (20 slides): new slides Outline, All 199,011 variants (table + cards from `fullk_*`), Thresholds without class weights (native clustered column chart from `thr_summary.csv` and the balanced runs), Grouping rules (table from `grouping_*`); calibration moved before the robustness section; texts that predated Step 16 corrected (protocol card, robustness card and notes, cost note, limits slide). `scripts/make_final_tables.py deck_numbers` now also writes `fullk`, `fullk_tests`, `thr`, `thr_tests`, `grouping` (old keys unchanged, checked). Validated with the pptx skill's `validate.py`; every slide rendered and checked. Open: presentation date (`DATE` in `build_final_deck.js`).


## 12-13 Dec 2026: Step 19: feature groups by dynamic clustering (after Sabri et al. 2024, DC-KNN)

- **Question** (asked by Doruk, who presented the paper): Sabri, Verde, Balzanella, Maturo, Tairi, Yahyaouy & Riffi (2024, J. Classif. 41:264-288, doi 10.1007/s00357-024-09471-5) find hidden subgroups inside every class with dynamic clustering (Diday 1971, *nuées dynamiques*) and adaptive distances (Diday & Govaert 1977) before a k-NN vote. Can the same machinery reveal hidden *feature* groups for the stages, instead of hand-made families or random splits? Run as an extra study: the Step 18 rows and files are unchanged, and the new rows are added beside them.
- **Adaptation** (`src/spsvm/dc_groups.py`; estimator option `auto_group={"method": "dc", ...}`, fitted inside `fit` on the training rows only). Objects = features. Profile of feature j: v_j = [|rank corr| with all p features, |missingness-indicator corr| with all p features] in [0,1]^{2p}: the two parts of the Step 15/18 similarity kept apart, so the weights show which part holds a group together. Modes:
  - *free*: all features into k groups or groups of at most s features; adaptive weights w_kd ∝ D_kd^{-1/(β-1)} per cluster (paper Eq. 18; W-k-means, Huang et al. 2005), prototypes = means;
  - *within families, separation*: the paper's own objective (Eq. 7) with the hand-made families as the a priori classes: compact subgroups far from the other families' centre z_gG; Eq. 12 prototypes, Eqs. 18-20; n_sub = 2 or chosen by silhouette (c = 2-5; the family stays whole if the best silhouette < 0.25, Kaufman & Rousseeuw 1990, as the paper suggests silhouette or elbow);
  - *within families, compact*: the free mode run inside every family (added because of the planted test below).
- **Deviations from the paper** (all in the module docstring): Eq. 9 for z_gG as printed multiplies the mean by c, so the plain mean is used; batch allocation instead of one object at a time (Algorithm 1); eps = 1e-3 × mean dispersion added to every D (Eq. 19 would give w = 1 to a zero-dispersion variable); profile variables constant across the clustered features dropped in the free mode (they took all the weight); β is not reported in the paper, so β = 2 and 4 are compared (Doruk's DC-KNN re-implementation used 4); 10 random starts, uniform initial weights 1/m as in Algorithm 1; stop when the partition no longer changes.
- **Planted test** (`tests/test_dc_groups.py`, 17 tests; whole suite 111 pass): the free mode recovers planted value blocks and a missing-together block for β = 2 and 4, and its criterion never increases. The paper's separation criterion cannot tell a true split from one that isolates a single feature (criterion at the true split 0.000444, at a singleton split 0.000411, so the singleton wins; with mean prototypes 0.00049 vs 0.000503). Its weights go to the variables that separate the family from the others, not to those that hold a subgroup together, which matches the Fisher-score reading in Doruk's own DC-KNN notes. The compact version prefers the true split (0.00031 vs 0.00064). Eq. 12 prototypes run away from the data: closed form mean + var / (mean − z_gG).
- **Runner** `scripts/run_grouping.py <repeat> --sub <sub> --dc [--beta 2 4] [--folds f] [--tag _f<f>]`, one job per (subsample, repeat, fold), 60 jobs (29 features and the wide 300 on `10k_seed0` and `10k_seed21_disjoint`), 7 at a time with single-threaded BLAS. 29 features: 35 rows per fold (25 DC rules + 2 × 5 random-halves draws), about 11 min per fold job while 7 ran, 4-29 s per SP-SVM fit. `scripts/summarise_grouping.py <sub> [--wide 300] --dc` reads the Step 18 files and the new ones (refuses duplicated rows) -> `results/grouping_<sub>[_k300]_dc_{folds,summary,tests}.csv`. Test families, Holm within each: vs_sp_main (25 rules), rand_vs_sp_main (the random halves), vs_lr, vs_random (same shape), vs_similarity (Step 18 "both" rule of the same shape), vs_prior (splits of C | A | P vs C | A | P), beta, objective, centre. Table `tables/tab_dc.tex` from `scripts/make_final_tables.py dc_table`; figure `figures/final_dc_weights.png` from `scripts/figure_dc.py` (main subsample, repeat 0, fold 0 training rows; weights in `results/dc_weights_fold0.csv`).
- **What it finds (29 features; main / replicate).**
  - Free mode, β = 4, 3 groups: exactly C | A | P in 13/15 and 14/15 folds (stability ARI 0.96 / 0.95). Of the Step 18 rules only correlation with 3 groups found it (3/15 and 5/15 folds; most often A12 | C1 P8 | C8). With β = 2 the predictors split (A12 P1 | C9 P1 | P6, stability 0.79 / 0.77). Weights of the fold-0 fit (β = 4): C9 is held together by its near-zero correlation with the missingness of A (0.43 of its weight), A12 by its near-zero correlation with the missingness of C and P (0.32 + 0.23), P8 by weak correlations with A values (0.25) and with C and A missingness (0.22 + 0.19). Groups are defined as much by what their members do not share as by what they share.
  - Free mode, 2 groups (both β): A12 + EVE | C9 + the other 7 predictors (14/15 and 15/15 folds): the correlation split, except that EVE (missing for 48.3% of the main subsample, like the frequencies at 38-89%; the other predictors ≤ 9%) joins the frequency group. At most 10 per group: A10 | gnomAD4 AF + Regeneron AF + P8 | C9.
  - Compact within C | A+P, 2 subgroups: A+P split into A and P in 12/15 (β = 2) and 15/15 (β = 4) folds on the main subsample, 14/15 and 15/15 on the replicate; conservation most often into the three phyloP scores (missing together for 8.2%) | GERP, phastCons, SiPhy. Silhouette: conservation into 3-4 groups, allele frequency into 2, the predictors kept whole (best silhouette < 0.25).
  - Separation (paper): unstable (with β = 2 the most frequent partition appears in 2-4 of 15 folds; stability 0.71-0.80), often isolates single features; Eq. 12 prototypes leave [0,1]: max |prototype| > 2 in 20-100% of the folds depending on the setting, up to 190 (main) and 245 (replicate). Mean prototypes stay in range (max 1.0) but are still unstable (stability 0.72 / 0.63).
- **Accuracy (29 features; BA %, 15 folds; main / replicate).** C | A+P 94.62 / 94.42; best DC rule: free mode, at most 10 per group, 94.50 / 94.49 (β = 4: −0.12 n.s. / +0.01 n.s.; β = 2: −0.12 / +0.06). No DC rule beats C | A+P on either subsample. Free-mode rules and the splits of C | A+P are level with LR (|Δ| ≤ 0.20, n.s.) and within 0.31 of C | A+P (worse after Holm on the replicate: free k3 β = 4 −0.31, p = 0.019; compact C | A+P n2 −0.31 / −0.29; separation C | A+P silhouette β = 4 −0.26; on the main subsample only compact C | A+P n2 β = 2, −0.22, p = 0.022). Splitting each of C, A and P (6-7 stages) loses 0.32-0.76 against C | A+P, but random halves of the three families lose as much (−0.55 / −0.66, p < 0.001; random halves of C | A+P −0.05 / −0.02, n.s.): the loss is the number of stages (as in D6), not the rule; DC within C | A | P vs random halves −0.10 to +0.15, n.s. Against random partitions of the same shape: no DC rule better; one worse after Holm (compact C | A+P n2 β = 2 on the replicate, −0.29, p = 0.015). Against the Step 18 "both" rule of the same shape: −0.04 to +0.17 (one Holm p = 0.043: at most 10, β = 4, main, +0.17). β: no difference (all Holm p ≥ 0.27). Objective: one of 16 comparisons significant (compact vs separation, C | A+P n2 β = 2, replicate, −0.31, p = 0.028). ROC-AUC: C | A+P ranks above every DC rule on the main subsample (Holm p ≤ 0.011) and above 22 of 25 on the replicate.
- **Reading (29 features).** Dynamic clustering with adaptive distances is the first training-only rule here that reliably reveals the three hand-made families (β = 4), and the compact within-family version reveals the A / P split hidden inside C | A+P and a phyloP subgroup inside conservation. It does not find a more accurate partition: C | A+P merges two of the families it finds, a supervised choice that no unsupervised clustering of features makes. The paper's own separation objective is not suited to clustering features with adaptive weights (unstable, singletons, runaway prototypes); the compact objective is. As in Step 18, the grouping shapes the view, not the accuracy.
- **Wide features (300, no predictor scores; main / replicate).** Same Step 15/18 settings (no per-column indicators, automatic groups below 5 columns merged); a priori families = the five domains; free mode k = 2, 3, 5 and at most 50 / 100 per group; within-domain modes n2 and silhouette; β = 2 and 4; 3 random-halves draws. 30 fold jobs; the second half ran while another session's analysis jobs (a different project) filled the memory, so 4 of the 7 jobs were paused (SIGSTOP) and resumed one at a time to keep 3 running (`scratchpad/dc/throttle.sh`); whole run 152 min. BA of every DC rule 92.74-93.11% / 92.19-92.67% (LR 92.87 / 92.45; five domains 92.83 / 92.30). None differs from LR (all Holm p ≥ 0.16) or from random partitions of the same shape (p ≥ 0.06). Above the five domains after Holm: free mode at most 50 per group (β = 4, main, +0.28, p = 0.0499; β = 2, replicate, +0.38, p = 0.001), compact silhouette (β = 4, replicate, +0.24, p = 0.036). Free mode k = 2: Pop130 R1 | everything else in every fold (stability 1.00), nearly the Step 15 correlation split; it ranks above the domains on both (ROC-AUC +0.0014, p = 0.047; +0.0016, p = 0.008) and above LR on the replicate (+0.0016, p = 0.012). With 3 or 5 groups and β = 2, conservation (with a few population features) forms its own stage in 6-12 of 15 folds; with β = 4 the population block splits instead (0 of 15). Separation (paper): mostly returns the five domains (ARI 0.94-1.00) because it splits off 1-2 features from most domains, which the 5-column minimum merges back (checked on main fold 0 without merging: Eq. 12 sizes 10+1, 130+6, 68+2, 59+1, 22+1; mean prototypes 45+91 for the population domain); prototypes up to 20,808 (replicate, silhouette β = 4). Compact: 7-10 stages, stability 0.68-0.98; with the silhouette it is above the separation version on the replicate (+0.15, +0.23, Holm p < 0.04). Several free-mode rules rank below random partitions on the replicate (ROC-AUC −0.0014 to −0.0031). Files `results/grouping_<sub>_k300_dc_*`.
- **Reading (both feature sets).** Dynamic clustering with adaptive distances finds structure that correlation alone misses (the three families on the 29 features, the A / P split inside C | A+P, conservation on the wide set with β = 2), but no more accurate stages: random partitions of the same shape are as accurate on both feature sets. The compact objective suits features; DC-KNN's separation objective, made to keep a class's subgroups away from the other classes, isolates single features and lets its prototypes leave the data. Not tried: DC as DC-KNN uses it, on the variants (hidden subgroups of variants inside each class) rather than on the features.
- **In the final report (13 Dec).** Section 3.5 "Groups by dynamic clustering" (profiles; free mode, Eq. eq:dc; within families, Eq. eq:dcsep with the deviations from the paper; silhouette rule; details); Section 4.11 "Groups by dynamic clustering" with Table `tab_dc` (`scripts/make_final_tables.py dc_table`), Figure `final_dc_weights.png` and paragraphs on what it finds, the paper's objective, accuracy, the 300 features and a reading; a sentence each in the abstract, intro (contributions), discussion (Groups can be found automatically; future work) and conclusion; unit-test description (111 tests) and the appendix code and scripts tables. New references: Sabri et al. 2024 (with doi), Diday 1971, Diday & Govaert 1977, Huang et al. 2005, Kaufman & Rousseeuw 1990 (all from the paper's reference list or standard texts; Sabri et al.'s author list checked against the PDF). Font: `\usepackage[T1]{fontenc}` added (asked 13 Dec; the author chose "most compatible"), so tectonic now sets Times like pdfLaTeX; one long command in the appendix wrapped in `sloppypar`. PDF 41 pages (38 before).
- **Deck.** New slide 19 "Dynamic clustering (DC-KNN) finds the families, not a better split" (weights figure + three cards; numbers from `numbers.json` key `dc`, written by `deck_numbers` from `results/grouping_*_dc_summary.csv`), outline card and agenda note updated; 21 slides; validated with the pptx skill's `validate.py` and rendered. The deck's node packages were reinstalled into the session scratchpad (asked first; the earlier scratch copy had been cleared).

## 13 Dec 2026: wrap-up: end-to-end review and version v1.0

- **Checks.** 111 unit tests pass. `make_final_tables.py` (all 23 parts) rebuilds every table of the final report and `docs/final_deck/numbers.json` byte for byte from the committed results files. `summarise_final.py`, `summarise_grouping.py` (Steps 18 and 19, both subsamples, 29 and 300 features), `summarise_thresholds.py` and `summarise_full_kernel.py` rebuild their summary and test files unchanged, with one exception. The four `grouping_*_dc_tests.csv` files came out in a different row order (same 212 / 156 rows, same values) because the test pairs were built from a Python set, whose order depends on the hash seed. `summarise_grouping.py` now sorts the variants; the files were rewritten in the sorted order and are identical under two hash seeds.
- **Provenance.** 53 of the 60 DC fold files record `2896a19+uncommitted`. The only change to the code they ran was the `labels` entry added to the `info` dict in `src/spsvm/dc_groups.py` (it does not change the groups); it was committed in 844eff6 together with the summaries, report and deck.
- **Final report.** Appendix: the Colab worker and runner are named as copies of `scripts/colab/`. A "Code availability" paragraph names the repository (private, access on request), the tag `v1.0`, the README, and the byte-for-byte rebuild of the tables. Rebuilt: 41 pages, Times.
- **Repository.** `README.md` rewritten (it was still the 23 Oct scaffold): results in brief, deliverables, layout, environment, commands in order. `requirements.txt` pinned to the versions of every reported result; `statsmodels` and `biopython` added (used by `summarise_standard.py` and `export_blosum62.py`); `pyarrow` dropped (never imported). `data/README.md` lists the data files and the scripts that make them.
- **Submission folder.** `scripts/make_submission.py` collects the deliverables of a tag into `../SPSVM-ClinVar_final_submission/` and a zip of it: proposal, the progress deck of 19 Nov (`35dd44a`) and progress report version 5, final report with a self-contained LaTeX source zip, final deck and notes, `git archive` of the tag, `SHA256SUMS`.
- **Open for the author.** Read-through of the final report; rehearsal; giving the instructor access to the private repository if it is to be read.
- **Presentation date (v1.1).** The author presents on 17 Dec 2026: set on the deck cover (`DATE`), deck rebuilt and validated (21 slides; only the cover changed). Tag `v1.1`; the submission folder is rebuilt from it. The final report is the same as at `v1.0`.

## 14 Dec 2026: standalone public repository

- **Repository.** This copy (github.com/doruktopcu/DC-SP-SVM, public) replaces the private development repository as the one to read. Every tracked file matched the development repository's final state (`v1.1`) before the changes below; the local data, the Colab bundle and the threshold score files were copied too and match `results/data_manifest.csv` (18/18) and `results/thr_scores_manifest.csv` (60/60).
- **Progress deck of 19 Nov.** Only in the development history before (commit `35dd44a`); now a file: `docs/progress_presentation/SPSVM_progress_presentation_19Nov.pptx` (SHA-256 `8412cfbd…`). `docs/SPSVM_mid_report_6slides.pptx` stays the later, updated version.
- **Submission folder.** `scripts/make_submission.py` takes every deliverable, the 19 Nov deck included, from one tag of this repository (default: the newest tag) into `../DC-SP-SVM_final_submission/` and its zip; the code archive is `DC-SP-SVM-<tag>.zip`.
- **Deck builders.** The theme helper is vendored as `docs/deck_tools/apply_theme.js` (unchanged, Apache License 2.0, license beside it) and the Node packages are pinned in `docs/package.json`; the builders no longer take an outside path. Rebuilt decks differ from the committed ones only in timestamps and random section IDs (final deck, 6- and 16-slide decks checked; the committed files were kept).
- **Final report.** The code-availability note names this public repository and the tag `v1.2`; PDF rebuilt (41 pages; the text differs only in that paragraph and the build date on page 1).
- **Open for the author.** Commit and tag `v1.2`; read-through of the final report; rehearsal.
