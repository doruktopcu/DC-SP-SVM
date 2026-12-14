# SP-SVM mid-term: 6-slide deck, slide titles and speaker notes

Built by docs/mid_report_deck/build_decks.js. File: docs/SPSVM_mid_report_6slides.pptx.

## Slide 1: Sequential Projection SVM for Genetic Variant Classification

Hello, I'm Doruk. My project asks one question: can we classify disease-causing genetic variants with a model whose decision you can actually look at, a two-dimensional map, without giving up accuracy? In five minutes I'll cover why, the method, and what the first results show.

## Slide 2: Most variants have no answer, and a score is not enough

A missense variant changes one amino acid in a protein. Is that change harmless or disease-causing? ClinVar is the main public database, and about 2.4 million of its variants are of uncertain significance. That is more than all the pathogenic and benign variants together. Computational predictors are one tool for closing that gap.

Why build another one, when REVEL or AlphaMissense already report very high accuracy? Three reasons. Guidelines count a computed score only as supporting evidence. Most strong tools are black boxes, and ensembles reuse each other's evidence. And many were trained on ClinVar or HGMD labels, so testing them on ClinVar overstates their accuracy. In my data, 6 of the 18 protein predictors were trained that way. So the goal is not a higher score. It is a decision you can inspect, at almost no cost in accuracy.

## Slide 3: 209,640 ClinVar missense variants, annotated with 184 tools

The data is my own ClinVar export, germline missense variants with at least one review star, annotated with OpenCRAVAT. That gives about 210 thousand variants, 62 thousand pathogenic and 147 thousand benign, across 15 thousand genes.

I built three evidence groups: conservation across species, how common the variant is in the population, and eight protein-level predictors that passed my circularity audit.

One surprise: allele frequency is missing for 59 percent of pathogenic variants but only 6 percent of benign ones. A variant never seen in healthy people is suspicious, so I keep missing as information. Experiments use a balanced subsample of ten thousand variants, always split by gene, so test genes are never seen in training.

## Slide 4: SP-SVM builds a 2D map one evidence group at a time

Instead of putting all features into one model, I go one evidence group at a time. Stage one trains an SVM on conservation only. Each variant becomes a point on a 2D map: the SVM score, and a second direction that keeps what the score misses. Stage two takes that point plus the allele-frequency features, trains a new SVM, and outputs a new 2D point. Stage three does the same with the protein predictors. A final classifier draws the boundary on the last map, shown on the right for genes the model never saw.

Two details keep this honest. The scores passed between stages are out-of-fold, so no stage learns from over-confident training scores. And every split is by gene.

## Slide 5: A two-stage 2D map matches the full RBF SVM

Every method here uses the same fifteen gene-disjoint folds. The full RBF SVM on all 29 features reaches 94.5 percent balanced accuracy. SP-SVM with the three stages of my proposal and only a two-dimensional map reaches 94.1. That equals logistic regression and the linear SVM, and it beats PCA by 2.7 points and PLS by one, both significant after correction.

The weak point was ranking: ROC-AUC of 0.96 against 0.98 for the full models. A logistic regression as the final classifier lifts it to 0.984, confirmed by nested cross-validation in all fifteen folds. The second finding is the number of stages. Splitting the same features into two stages, conservation first and then allele frequency and protein predictors together, reaches 94.5 percent and a ROC-AUC of 0.986. The inner loop chose that split in fourteen of fifteen folds. So a two-dimensional map equals the full RBF SVM in accuracy and beats it in ranking, and this held on fresh data and on three times more variants.

## Slide 6: Where it stands, and what comes next

I also tried other design changes: linear stages, no cross-fitting, a residual or orthogonal second coordinate, three or four map dimensions, other group orders and tuning. None improved on the baseline. Further checks: probabilities are well calibrated, removing the missing-value indicators costs about 1.4 points, and random splits score only 0.1 to 0.2 points higher than gene-disjoint ones. A second tabular dataset, breast-cancer measurements, shows the same pattern, and the logistic final classifier fixes the ranking there too.

Since then I cleaned the data to 199 thousand missense variants and repeated everything: the two-stage map reaches 94.6 percent, 0.2 points above the full RBF SVM. Amino-acid substitution features and tuning the kernel width add nothing, and the protein predictors carry most of the signal. I dropped the map of uncertain variants, because they have no ground truth. Next: the final figures, the final report and presentation. Thank you.
