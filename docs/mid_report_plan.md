# Mid-report additions: plan (written 13 Nov 2026)

Slides PDF due Wednesday 18 Nov 2026 (evening). Goal: turn "pipeline done, model not run" into early, honest results. Slide text lives in `docs/mid_report_slides.md` and is updated as each item lands.

Ground rules still apply (see `data/clinvar_base_data_s/data_preprocess.md`): every step is scripted, writes new files, keeps originals, and is logged.

## Status (13 Nov 2026)

All four items are done (audit on 14 Nov). Results are in `REPORT.md`, the audit in `results/feature_audit.md`, and the slide notes are updated. The audited protein predictors were also added as a third stage.

## Order of work

| # | Item | Effort | Slides affected |
|---|---|---|---|
| 1 | EDA figures | ~0.5 day, in parallel with #2 | Slide 3 (data) |
| 2 | First gene-disjoint baseline on ClinVar | ~1 day | Slides 4, 5 |
| 3 | First 2D SP-SVM map on ClinVar | ~1 day, after #2 | Slide 4 |
| 4 | (Optional) circularity audit, first pass | only if 1–3 finish early | Slide 5 |

### 1. EDA figures
- Class balance (P/LP vs B/LB).
- Missingness per feature group (motivates design choice D5).
- Distributions by class for three or four key features, e.g. phyloP, gnomAD allele frequency, AlphaMissense.
- Output: `figures/`, scripted.

### 2. First gene-disjoint baseline
- Balanced subsample of about 10k variants (5k per class), fixed seed, counts recorded.
- Features: only groups that cannot be circular, so the result stands before the audit: conservation (phyloP, phastCons, GERP, SiPhy) and allele frequency (gnomAD, ALFA, 1000 Genomes).
- Models: logistic regression, linear SVM, RBF SVM. Imputation and scaling fitted inside each training fold.
- Splits: gene-grouped 5-fold CV. Also run once with a random split to show the leakage gap, labelled as optimistic.
- Metrics: balanced accuracy, macro-F1, MCC, ROC-AUC, mean ± sd over folds.
- Label: "preliminary, default hyperparameters, no nested CV". Full nested CV is for the progress report.
- Output: `results/*.csv` with package versions and the git commit.

### 3. First 2D SP-SVM map
- Adapt the pilot's kernel-stage SP-SVM (`pilot/spsvm_pilot_kernel.py`) to named feature groups, two or three stages.
- Same subsample and gene-grouped folds as #2, so the numbers sit side by side.
- Figure: test variants in the final 2D space, coloured by label.

### 4. Circularity audit, first pass (optional)
- Table of ClinPred, MetaSVM, MetaLR, M-CAP, REVEL, VEST4, BayesDel: trained on ClinVar/HGMD (yes / no / unclear), each with its paper. Verified from the papers, not guessed.
- Output: `results/feature_audit.md`.

Feature groups needed by #2 and #3 go into one config file (`src/spsvm/feature_groups.py`) as part of the work.
