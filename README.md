# Sequential Projection SVM for ClinVar missense variants

CMP730 Pattern Classification, Hacettepe University, Fall 2026. Individual project of Doruk Topcu
(instructor: Assoc. Prof. Dr. Cemil Zalluhoğlu).

The **Sequential Projection SVM (SP-SVM)** classifies missense variants as pathogenic or benign on a
two-dimensional map that it builds one evidence group at a time. At each stage an SVM folds the previous two
coordinates and the next feature group into two new coordinates: an out-of-fold RBF-SVM score and a linear-SVM
direction. A final classifier works on the last map, so every prediction can be followed stage by stage.

## Results in brief

Balanced subsample of 10,000 clean missense variants, 29 features in three groups (conservation C, allele
frequency A, eight audited protein predictors P), 15 gene-disjoint folds (5 folds × 3 repeats), all settings
chosen inside the training folds, paired Wilcoxon tests with Holm correction
(`results/final_10k_seed0_summary.csv`, mode `core`):

| Method | Balanced accuracy (%) | ROC-AUC |
|---|---|---|
| **SP-SVM, 2 stages C \| A+P, logistic final (main)** | **94.62** | **0.988** |
| Linear SVM, all 29 features | 94.52 | 0.988 |
| Logistic regression | 94.49 | 0.988 |
| RBF-SVM, all 29 features | 94.40 (−0.21, Holm p = 0.017) | 0.984 |
| PLS-2 + RBF-SVM | 93.49 | 0.968 |
| PCA-2 + RBF-SVM | 92.19 | 0.956 |

- On all 199,011 clean variants with balanced class weights: SP-SVM 94.84%, RBF-SVM 94.79%, logistic regression
  94.60% (SP-SVM above logistic regression on 15 of 15 folds; ROC-AUC 0.988 vs 0.980 for the RBF-SVM;
  `results/fullk_*`). Without weights the RBF-SVM leads by 0.14 at the default threshold; a threshold chosen on
  the training folds removes the gap (`results/thr_*`).
- The probabilities are the best calibrated of all methods (Brier 0.040, ECE 0.013).
- Missing-value indicators are the design choice that matters most (0.6–1.0 points). Fewer, larger stages are
  better. Linear stages, cross-fitting, group order, the second coordinate and extra coordinates change little.
- A one-shot 2D projection is as accurate: the sequential build adds the stage-by-stage view, not accuracy.
- 322 features without any predictor score (Step 15): the map is as accurate as logistic regression (93.05%),
  about two points below the 29 features with predictors.
- Splitting the features into stages (Steps 18–19): no training-only rule beats the hand-made C | A+P. Dynamic
  clustering with adaptive distances (after DC-KNN, Sabri et al. 2024) recovers C | A | P in 13 of 15 folds from
  the training data alone, but random partitions of the same shape are as accurate. The grouping shapes the
  view, not the accuracy.

`REPORT.md` is the lab notebook: every number there names the results file it comes from.

## Deliverables

| Deliverable | File |
|---|---|
| Proposal (submitted 22 Oct) | `docs/proposal_submitted/` |
| Progress presentation (19 Nov) | `docs/progress_presentation/SPSVM_progress_presentation_19Nov.pptx` (as presented) |
| Progress report (submitted 26 Nov, version 5) | `docs/progress_report/SPSVM_progress_report_v5.pdf` (source `progress_report_v5.tex`) |
| **Final report** (elsarticle, 41 pages) | `docs/final_report/final_report.pdf` (source `final_report.tex`, `sections/`, `tables/`) |
| **Final presentation** (17 Dec, 21 slides) | `docs/SPSVM_final_presentation.pptx`, speaker notes `docs/final_presentation_notes.md` |

Earlier report and deck versions are kept beside them; `docs/SPSVM_mid_report_6slides.pptx` is the progress deck as
updated after the presentation (later numbers). The tag `v1.2` marks this version of the final report and presentation.
`scripts/make_submission.py` collects all deliverables of a tag into one folder and a zip (default: the newest tag):

```bash
python scripts/make_submission.py               # -> ../DC-SP-SVM_final_submission/ and its .zip
```

## Repository layout

```
src/spsvm/        estimator.py (SequentialProjectionSVM), baselines.py, feature_groups.py, substitution.py,
                  auto_groups.py (automatic stage groups), dc_groups.py (groups by dynamic clustering), thresholds.py
tests/            111 unit tests (estimator 32, automatic groups 25, dynamic clustering 17, features and baselines 27, thresholds 10)
scripts/          data preparation, experiment runners (run_*.py), summaries (summarise_*.py), tables and figures
scripts/colab/    worker and runner for the Google Colab bundle (all-variant kernel fits)
results/          one CSV row per (method, repeat, fold), plus *_summary.csv and *_tests.csv; feature audits
figures/          every figure of the reports and slides
docs/             proposal, progress reports, final report, slide decks and their builders (deck_tools/: theme helper)
pilot/            the proposal's prototypes (WDBC and synthetic data)
data/             local data, not in the repository (see data/README.md)
CLAUDE.md         project brief, data facts and decisions, step by step
REPORT.md         lab notebook
```

## Environment

All reported results use Python 3.12.1 with the pinned packages of `requirements.txt`:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests        # 111 passed
```

Keep scikit-learn at 1.6.0. `StratifiedGroupKFold` builds different folds in other versions (none of the 15 test
folds coincide between 1.6.0 and 1.8.0), so fold-by-fold comparisons need this exact version. The all-variant
kernel fits ran on Google Colab (Python 3.13.18, NumPy 2.4.6, the same scikit-learn 1.6.0); the folds and a
reference fold were checked to be identical to the laptop's.

## Reproducing

**Data** (not in the repository). The input is a ClinVar download of 23 Oct 2026: germline missense SNVs with
at least one star, labelled Benign, Likely benign, Pathogenic or Likely pathogenic. It was annotated with
OpenCRAVAT 3.2.3 (hg38, 184 annotators). `data/README.md` lists the files; `results/data_manifest.csv` holds
their SHA-256 checksums. Then run, in order, from the project root:

```bash
python scripts/link_opencravat_labels.py
python scripts/eda_columns.py
python scripts/preprocess_features.py
python scripts/apply_candidate_drops.py
python scripts/extract_groups.py
python scripts/export_blosum62.py
python scripts/build_clean_dataset.py      # cleaning standard -> clean_v2.csv.gz, results/clean_funnel.csv
python scripts/draw_clean_disjoint.py      # three disjoint 10k subsamples
python scripts/data_summary_clean.py
python scripts/data_manifest.py
python scripts/build_wide_features.py      # 322 features without predictor scores
```

**Experiments.** Each runner writes one CSV per job into `results/`, with the package versions and git commit
in every row. The commit IDs in the committed results files (e.g. `c52c94b+uncommitted`) are those of the
project's development repository, where the runs were made; this repository is a clean copy of its final state
and does not include that history. The code under `src/`, `tests/` and the experiment scripts is unchanged from
there; the changes made here touch only documentation, the report's code-availability note, the submission script
and the deck builders.

```bash
python scripts/run_final.py <mode> <repeat> [subsample]   # modes core order tuned calib leak robust full, repeats 0 1 2; then timing
python scripts/summarise_final.py
python scripts/run_wide.py <k> <repeat> [subsample]       # k = 100 200 300 (Step 15); summarise_wide.py [subsample]
python scripts/run_full_kernel.py run <method> <repeat> <fold>   # all 199,011 variants (Step 16); or the Colab bundle:
python scripts/make_colab_bundle.py                        # -> colab/ (git-ignored); thresholds bundle: make_colab_bundle.py thresholds
python scripts/summarise_full_kernel.py
python scripts/run_thresholds_linear.py && python scripts/summarise_thresholds.py   # Step 17
python scripts/run_grouping.py <repeat> --sub <sub> [--wide 300] [--dc]           # Steps 18-19
python scripts/summarise_grouping.py <sub> [--wide 300] [--dc]
```

`REPORT.md` gives the exact arguments of every study, and the final report's appendix (Table C.30) lists every
script with its output.

**Tables, figures, report, slides.**

```bash
python scripts/make_final_tables.py      # every table of the final report + docs/final_deck/numbers.json
python scripts/figures_final.py && python scripts/figures_wide.py && python scripts/figures_report.py && python scripts/figure_dc.py
cd docs/final_report && tectonic final_report.tex   # or pdflatex + bibtex; T1 fontenc gives Times in both
```

The deck builders need Node (tested with 24.15) and the packages pinned in `docs/package.json` (pptxgenjs 4.0.1,
react 18.3.1, react-dom 18.3.1, react-icons 5.3.0, sharp 0.33.5). The theme helper `docs/deck_tools/apply_theme.js`
is included (Apache License 2.0, `docs/deck_tools/LICENSE-apply_theme.txt`; taken unchanged from Anthropic's pptx
skill). From the project root:

```bash
npm install --prefix docs
node docs/final_deck/build_final_deck.js          # final deck + speaker notes
node docs/mid_report_deck/build_decks.js          # 6- and 16-slide progress decks + notes
```

A rebuilt deck differs from the committed file only in timestamps and random section IDs.

Rerunning `make_final_tables.py` on the committed results files reproduces every table and `numbers.json`
byte for byte (checked 13 Dec 2026).

## Project files elsewhere

Course Drive folder (deliverables by date): https://drive.google.com/drive/folders/1tLO-3SB9OpoZida_4JlWoTKE0ua-ZDeW
