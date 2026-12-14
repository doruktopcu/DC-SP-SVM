# SP-SVM mid-term: 16-slide deck, slide titles and speaker notes

Built by docs/mid_report_deck/build_decks.js. File: docs/SPSVM_mid_report_16slides.pptx.

## Slide 1: Sequential Projection SVM for Genetic Variant Classification

Hello, I'm Doruk. My project asks one question: can we classify disease-causing genetic variants with a model whose decision you can actually look at, a two-dimensional map, without giving up accuracy? I'll cover why, the method, and what the first results show.

## Slide 2: Most ClinVar variants still have no clinical answer

When a patient's genome is sequenced we find thousands of variants. Most are harmless, a few cause disease, and the clinician needs to know which. Missense variants are among the hardest cases: they change one amino acid, so the protein is still made, just slightly different.

ClinVar is the main public database. About 2.4 million germline variants in it are of uncertain significance, more than the pathogenic, likely pathogenic, benign and likely benign variants put together. Each of those is a result that cannot be acted on.

## Slide 3: Existing predictors score well, but a score is not enough

Why build another classifier? First, guidelines count a computational score only as supporting evidence, the weakest level. One reason is that you cannot see why a tool said what it said. Second, most strong predictors are black boxes, and ensemble tools are built on other tools, so the same evidence is counted more than once. Third, circularity: many tools were trained on ClinVar or HGMD labels, so testing them on ClinVar partly tests them on their own training data. Grimm and colleagues showed this in 2015. So my goal is not to beat their accuracy. It is a decision you can read, and an honest measurement of what that costs.

## Slide 4: 209,640 ClinVar missense variants, annotated with 184 tools

The data is my own ClinVar export: germline missense variants with at least one review star and no conflicting classifications, annotated with OpenCRAVAT using 184 annotators. About 210 thousand variants, 62 thousand pathogenic and 147 thousand benign, across 15 thousand genes.

Three evidence groups: conservation, allele frequency, and eight audited protein predictors. Allele frequency is missing for 59 percent of pathogenic variants but only 6 percent of benign ones, so I keep missing as information. Experiments use a balanced subsample of ten thousand variants.

## Slide 5: 6 of 18 protein predictors used ClinVar or HGMD labels

Before using any predictor I checked its paper for the labels it was trained on. Six were trained on ClinVar or HGMD labels: REVEL, VEST, BayesDel, ClinPred, MetaRNN and VARITY. They are removed. Four more are held out as a conservative choice: MetaSVM and MetaLR, PolyPhen-2 and CADD, because their training data overlaps ClinVar indirectly. Eight are kept.

Two caveats. For several kept tools I read only the abstract. And even the kept tools are not fully independent of the labels, because ClinVar submitters use some of them as evidence. No feature filter removes that.

## Slide 6: Every comparison: same gene-disjoint folds, paired tests

The protocol is strict. Splits are gene-disjoint: gene is the group, so test genes never appear in training. Five folds, three repeats, fifteen folds in total. Everything is fit inside the training fold, including scaling, imputation and every model, and the cross-fitted stage scores are out-of-fold. Metrics are balanced accuracy, ROC-AUC, MCC and macro-F1. Comparisons use paired Wilcoxon tests across the fifteen folds with Holm correction.

## Slide 7: SP-SVM builds a 2D map one evidence group at a time

Instead of putting all features into one model, I go one evidence group at a time. Stage one trains an SVM on conservation only. Each variant becomes a point on a 2D map: the SVM score, and a second direction that keeps what the score misses. Stage two takes that point plus the allele-frequency features, trains a new SVM, and outputs a new 2D point. Stage three does the same with the protein predictors. A final classifier draws the boundary on the last map, shown on the right for genes the model never saw.

Two details keep this honest. The scores passed between stages are out-of-fold, so no stage learns from over-confident training scores. And every split is by gene.

## Slide 8: On held-out genes the classes separate along one diagonal

This is the map itself, for one test fold of 1,963 variants from genes the model never saw. After stage one, conservation separates the classes only partly. After stage two, the benign cluster moves left and spreads. After stage three, the two classes sit on opposite ends of one diagonal, and the black line is the final decision boundary. The second coordinate is 92 percent correlated with the first, which means the map is closer to one dimension bent into a curve than a full plane.

## Slide 9: All methods on the same 15 gene-disjoint folds

Here are all methods on the same folds. The full RBF SVM reaches 94.5. SP-SVM with a two-dimensional map and three stages reaches 94.1 with an RBF final classifier, and 94.1 with a logistic-regression final chosen by nested cross-validation. With two stages instead of three it reaches 94.5, the same as the full RBF SVM. Against other ways of getting to two or three dimensions it does better: 2.7 points above PCA, one point above PLS, all significant after correction. A one-shot 2D SVM projection ties with the three-stage design on accuracy. The difference is that SP-SVM shows the evidence stage by stage.

## Slide 10: The ranking gap came from the final classifier

The weak point was ranking: ROC-AUC of 0.959, below the full models at 0.983 to 0.985. I suspected the final RBF SVM on the map. Replacing it with a logistic regression raises ROC-AUC to 0.984, a gain of 0.025 that survives correction, with no change in accuracy. Tuning the RBF's C by inner cross-validation gives only 0.004. So the gap came from the final classifier, not from the map.

## Slide 11: Nested CV picks the same final classifier

I chose logistic regression after seeing the test folds, so I confirmed it with nested cross-validation. Inside each training fold, an inner loop scored logistic regression against the RBF SVM by ROC-AUC. It picked logistic regression in all fifteen folds, so the nested result is identical to the fixed logistic result: AUC 0.9836. Balanced accuracy is 94.07, 0.06 points below the RBF final, which is not significant. The limit: only two final classifiers were compared, and the stage settings are still at defaults.

## Slide 12: Fewer stages are better: two stages match the full RBF SVM

A late finding. The same 29 features can be split into any number of stages. One stage, a single two-dimensional map of everything, reaches 94.4. Two stages, conservation first and then allele frequency with protein predictors, reach 94.5. Three stages, my original design, reach 94.1, and six stages 93.8. Fewer stages are better, plausibly because each stage compresses its input to two numbers and loses information. I noticed this after seeing the folds, so I confirmed it with nested cross-validation among five partitions: it was chosen in fourteen of fifteen folds, and the nested result is 94.50, equal to the full RBF SVM and 0.43 points above three stages. It held on three fresh ten-thousand-variant draws and on thirty thousand variants: equal to the full RBF SVM each time, and 0.3 to 0.6 points above three stages. Caveat: the five candidates were mine, and all the data come from one ClinVar export.

## Slide 13: With three stages, no design change helped

I tested design changes against the baseline map. Linear stages whose second axis repeats the score collapse the map: correlation 1.00, accuracy down 0.28 points. That was partly my implementation, so I repeated it with an orthogonal second axis: still 0.2 to 0.3 points worse than RBF stages. An orthogonal axis on RBF stages lowers the correlation to 0.86 but costs 0.3 to 0.4 points. A residual second coordinate costs 0.2 points, and turning off cross-fitting costs a little. Other group orders stay within 0.15 points, and a third or fourth coordinate adds nothing. So with three stages nothing helps; the one thing that does is fewer stages.

## Slide 14: Further checks do not change the picture

Several further checks. Probabilities of the logistic final classifier are well calibrated, with an expected calibration error of 0.015. Random splits score only 0.06 to 0.21 points higher than gene-disjoint ones, so gene leakage is small here. Without the missing-value indicators every method loses 1.2 to 1.4 points: the model relies on the fact that a value is absent from population databases. SVM-RFE, which removes features, gives 89.6 percent with two features, far below a two-dimensional map that combines them. Nested tuning of C and gamma changes nothing, and so does tuning the stage gamma. With 30,000 variants every method gains 0.1 to 0.3 points and the gaps stay. On the breast-cancer dataset the pattern holds: SP-SVM is within 0.3 points, its ranking is weaker with the RBF final and fixed by the logistic final, to 0.994.

## Slide 15: On the cleaned data the two-stage map is still best, and new features add nothing

I then fixed one cleaning standard: from 209,792 export rows I removed rows without annotation, repeated rows, risk-allele-only labels, zero-star rows, and everything that is not missense on the primary transcript. 199,011 variants remain, 60 thousand pathogenic and 139 thousand benign. I repeated all methods on a balanced 10k subsample. The baselines are all within 0.2 points; the two-stage SP-SVM is best at 94.62, 0.21 above the RBF SVM, with a Holm p of 0.024. Nineteen amino-acid substitution features, BLOSUM62, Grantham distance and others, add nothing, because the protein predictors already encode them. Tuning the stage kernel width gives 94.54 to 94.61, flat. In a one-fold look at four stages the AUC of the stage score rises from 0.89 with conservation to 0.95, 0.98 and 0.98, and the protein predictors carry most of the signal. Variants of uncertain significance are not used: they have no ground truth.

## Slide 16: What the results do and do not show yet

What the results show: with two stages a two-dimensional map matches the full-feature RBF SVM, its ranking matches the linear models with a logistic final, and both choices hold under nested cross-validation. What they do not show yet: the results are on one ten-thousand-variant subsample, though 30,000 variants and all-variant runs for linear models agree; the five partitions were chosen by me; no DNA or protein sequence is used; 4.4 percent of the subsample are not missense on the main transcript, which a sensitivity analysis shows does not change the conclusions; and the uncertain variants have no ground truth, so that map was dropped. Since this talk's first version I also cleaned the data (199 thousand missense variants), added substitution features and tuned the stage gamma: neither helped.

## Slide 17: Next: final figures, then the deliverables

Done since: a cleaning standard (199,011 variants), amino-acid substitution features, stage gamma tuning, and a first stage-by-stage analysis. Left: the final figures, the final presentation on 17 or 24 December and the final report in the course template. Thank you.
