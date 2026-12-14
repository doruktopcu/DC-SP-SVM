Preliminary results: 10k balanced subsample, conservation + allele frequency + 8 audited protein predictors, 5-fold gene-disjoint CV x 3 repeats (15 folds, mean ± sd), default hyperparameters, no nested CV.
Source: results/results_table_prelim.csv (made by scripts/make_results_table.py).

| Method | Dimension | Balanced accuracy (%) | MCC | ROC-AUC |
|---|---|---|---|---|
| Logistic regression | 29 (all) | 94.14 ± 0.42 | 0.882 | 0.985 ± 0.002 |
| Linear SVM | 29 (all) | 94.13 ± 0.46 | 0.882 | 0.985 ± 0.002 |
| RBF SVM | 29 (all) | 94.50 ± 0.50 | 0.889 | 0.983 ± 0.003 |
| Gaussian naive Bayes | 29 (all) | 89.44 ± 0.70 | 0.790 | 0.953 ± 0.005 |
| PCA-3 + RBF SVM | 3 | 91.53 ± 0.56 | 0.830 | 0.960 ± 0.006 |
| PLS-3 + RBF SVM | 3 | 93.58 ± 0.48 | 0.871 | 0.973 ± 0.004 |
| PCA-2 + RBF SVM | 2 | 91.43 ± 0.56 | 0.828 | 0.954 ± 0.007 |
| PLS-2 + RBF SVM | 2 | 93.16 ± 0.34 | 0.862 | 0.967 ± 0.004 |
| One-shot 2D SVM projection + RBF SVM | 2 | 94.12 ± 0.43 | 0.882 | 0.965 ± 0.004 |
| LDA-1 + RBF SVM | 1 | 93.55 ± 0.54 | 0.870 | 0.964 ± 0.004 |
| **SP-SVM, 3 stages (pilot 2nd coordinate)** | 2 | **94.13 ± 0.34** | 0.882 | 0.959 ± 0.003 |
| **SP-SVM, 3 stages (residual 2nd coordinate)** | 2 | **93.92 ± 0.38** | 0.878 | 0.961 ± 0.003 |
