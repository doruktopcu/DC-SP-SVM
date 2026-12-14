# Data (not committed)

The data files are not in the repository (size, third-party databases). Their SHA-256 checksums are in
`results/data_manifest.csv`; check a rebuilt file against them.

Everything lives in `data/clinvar_base_data_s/`:

| File | What it is | Made by |
|---|---|---|
| `clinvar_download_20261022_180912.tsv` | ClinVar download: germline missense SNVs, ≥1 star, Benign / Likely benign / Pathogenic / Likely pathogenic | ClinVar website (see `EXTRACTION.md`) |
| `opencravat_input.txt`, `opencravat_input_hgvs.txt` | OpenCRAVAT input built from the download, one line per variant | `EXTRACTION.md` |
| `opencravat_input.txt.sqlite` | OpenCRAVAT 3.2.3 result, hg38, 184 annotators (3.5 GB) | OpenCRAVAT job 261022-225420 |
| `annotated_with_clinvar_labels.csv` | OpenCRAVAT rows joined to the download's labels by input line | `scripts/link_opencravat_labels.py` |
| `processed_features.csv.gz`, `processed_features_v2.csv.gz` | column profile and drops (110, then 96 columns) | `scripts/preprocess_features.py`, `scripts/apply_candidate_drops.py` |
| `extract_groups.csv.gz` | identifier, label and feature-group columns | `scripts/extract_groups.py` |
| `clean_v2.csv.gz` | the cleaning standard: 199,011 clean missense variants | `scripts/build_clean_dataset.py` |
| `clean_10k_seed0.csv.gz` | main balanced subsample (5,000 per class) | `scripts/build_clean_dataset.py` |
| `clean_10k_seed{21,22,23}_disjoint.csv.gz` | three subsamples sharing no variant with the main one | `scripts/draw_clean_disjoint.py` |
| `clean_30k_seed0.csv.gz` | 30,000-variant balanced subsample | `scripts/build_clean_dataset.py` |
| `wide_v1.csv.gz` | 322 measured or curated features without predictor scores | `scripts/build_wide_features.py` |
| `subsample_*.csv.gz` | subsamples before the cleaning standard (earlier tables only) | `scripts/draw_subsample.py` |
| `data_preprocess.md`, `EXTRACTION.md` | processing log (Steps 1–13) and extraction record | by hand |

Older files at the top of `data/` (`full_cravat_v3_63k.csv`, `clinvar_result_full_context_from_clinvar.txt`,
`clin_var_ids.txt`) are the first 63k export, kept for reference only. No reported result uses them.

The `clinvar__*` and `clinvar_acmg__*` columns carry the label and are never features. Predictors trained on
ClinVar or HGMD labels were removed; see `results/feature_audit.md`.
