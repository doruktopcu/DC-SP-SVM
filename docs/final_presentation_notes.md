# SP-SVM final presentation: slide titles and speaker notes

Built by docs/final_deck/build_final_deck.js from docs/final_deck/numbers.json. File: docs/SPSVM_final_presentation.pptx.

## Slide 1: Sequential Projection SVM: an inspectable 2D classifier for ClinVar missense variants

Hello, I'm Doruk. My project asks one question: can we classify disease-causing genetic variants with a model whose decision you can look at, a two-dimensional map built one group of evidence at a time, without giving up accuracy? I'll cover the problem, the data, the method, and then the results, including what did not work.

## Slide 2: Outline

The talk has six parts: the problem and the idea of the method; the data and the audit of the predictors; the evaluation protocol; the results on the main subsample; how far they hold, up to all clean variants; and three studies beyond the proposal, before the limits and the conclusion.

## Slide 3: Most variants have no answer, and a score is not enough

A missense variant changes one amino acid in a protein, and the question is whether that change causes disease. In ClinVar, the main public database, about 2.4 million germline variants are of uncertain significance, more than all definite classifications together.

Computational predictors help, but guidelines count them only as supporting evidence. They return one number with no view of the evidence, ensembles count the same evidence twice, and many were trained on ClinVar or HGMD labels, so testing them on ClinVar is circular. My goal is therefore not a higher score. It is a decision you can inspect, and an honest measurement of what that costs.

## Slide 4: SP-SVM folds one evidence group at a time into a 2D point

The Sequential Projection SVM goes one evidence group at a time. Stage one takes the conservation features, trains an RBF SVM, and turns each variant into a point: the SVM score, and a second, linear direction. Stage two takes that point together with the next group, trains a new SVM, and again outputs two numbers. After the last stage a final classifier draws the boundary on the map.

Two details keep it honest. The scores passed between stages are out-of-fold, computed by models that did not see the variant, with folds split by gene. And the final classifier is a logistic regression, which I'll come back to.

## Slide 5: 199,011 clean ClinVar missense variants, three evidence groups

The data are my own ClinVar download of 23 October 2026: germline missense single-nucleotide variants, benign to pathogenic, at least one star. I annotated them with OpenCRAVAT using 184 annotators and linked the labels back by input line. Then one cleaning standard: drop unannotated and repeated rows, risk-allele-only labels, zero-star rows, and every variant that is not missense on the primary transcript. 199,011 variants remain, 60,072 pathogenic, in 15,052 genes.

The features form three groups: conservation, allele frequency and eight protein predictors. One fact shapes everything later: the whole allele-frequency group is missing for 59.7 percent of pathogenic variants but 5.3 percent of benign ones.

## Slide 6: Predictors trained on ClinVar labels were removed before modelling

Before using any predictor, I read its paper for the labels it was trained on. Six were trained on ClinVar or HGMD labels, among them REVEL and ClinPred: removed. Four have other disease-label supervision or use removed tools as inputs: held out. Eight are kept: SIFT, PROVEAN, MutationAssessor, LRT, EVE, ESM1b, PrimateAI and AlphaMissense. A limit: for several kept tools I read only the abstract, and ClinVar submitters use some of them as evidence, which no filter can remove.

## Slide 7: One protocol for every number: gene-disjoint, nested, paired

Every number today comes from one protocol. The main subsample has ten thousand clean variants from 3,968 genes, five thousand per class. Folds are gene-disjoint, five folds times three repeats, so a test gene is never seen in training. Every setting that is selected, the partition, the order, C and gamma, is chosen by an inner cross-validation inside the training fold. Methods are compared on the same fifteen folds with paired Wilcoxon tests and Holm correction. Then I repeat the main comparison on three more subsamples that share no variant with the first, on thirty thousand variants, and on all 199,011 clean variants.

## Slide 8: The map: conservation first, then frequency and protein evidence

This is the map for one test fold: 2,057 variants from genes the model never saw. After conservation alone, on the left, the classes overlap: the sign of the stage score gives 82.5 percent balanced accuracy. After the second stage, with allele frequency and the protein predictors, benign variants move left and spread downwards, pathogenic ones gather top right, and the dashed line is the final boundary: 94.0 percent. 277 variants of this fold moved to the right side, 53 to the wrong side; the panel on the right shows ten of them. The two coordinates correlate at 0.85: the map is closer to a bent line than a full plane.

## Slide 9: A 2D map matches the models that see all 29 features

Here are the main numbers on the same fifteen folds. The two-stage SP-SVM reaches 94.62 percent balanced accuracy and a ROC-AUC of 0.988. The RBF SVM on all 29 features is 0.21 points lower, with Holm p = 0.017, and ranks worse. Logistic regression and the linear SVM are level with it. Tuning the RBF SVM by nested CV gives 94.41. So the main goal of the proposal, closing the gap to the full RBF SVM with a two-dimensional map, is met on this data.

## Slide 10: Other 2D views lose accuracy, except a one-shot linear projection

How does it compare with other ways to get to two dimensions? PCA loses more than two points, PLS about one, Fisher's direction 0.7, and keeping the best two or three features loses two to three points. But one baseline is as good: projecting all features onto two linear SVM directions at once, with the same logistic final classifier, gives 94.49 percent and the same ROC-AUC. On these features one linear direction already carries nearly everything. So the sequential build does not buy accuracy. What it buys is the stage-by-stage view you saw on the map.

## Slide 11: Design choices D1–D6: missing values matter most

These are the six design choices of the proposal, each against its reference on the same folds; filled dots survive Holm correction. Missing values matter most: without the missing-value indicators the model loses 0.64 to 0.97 points, and skipping a stage whose group is missing loses 1.03, because a skipped point cannot say that the data were missing. More stages cost accuracy. Linear stages cost a little. Cross-fitting, the residual or orthogonal second axis, more coordinates and the group order change balanced accuracy by less than the fold-to-fold noise.

## Slide 12: Fewer, larger stages are better; more coordinates add nothing

The number of stages and the map dimension. A third or fourth coordinate changes nothing, for two or three stages. The number of stages does matter: one stage gives 94.59, two 94.62, three 94.32 and six 94.04. Every stage compresses its input to two numbers, so splitting evidence that works together loses information. The inner loop, choosing among partitions inside each training fold, always kept conservation first and allele frequency with the protein predictors together.

## Slide 13: Probabilities are calibrated; the price is training time

Two practical checks. Probabilities: with the logistic final classifier, SP-SVM has the best-calibrated probabilities of all methods, a Brier score of 0.040 and an expected calibration error of 0.013, just ahead of logistic regression. The version in my proposal, an RBF final classifier with Platt scaling, has the worst Brier score: Platt scaling is monotone, so it cannot fix a weak ranking. Cost: SP-SVM is slow. A two-stage fit takes 4.93 seconds on eight thousand variants, about 108 times a linear SVM and 16 times an RBF SVM. On all 199,011 variants one fit took about 2.5 hours, against seconds for the linear models.

## Slide 14: The result holds on disjoint subsamples and more data

Does it hold beyond one subsample? On three more ten-thousand-variant subsamples that share no variant with the first, and on thirty thousand variants, the two-stage SP-SVM is between 0.00 and 0.13 points from the RBF SVM and level with the linear models, and three stages are always below two. Random instead of gene-disjoint folds would add only 0.10 points, so gene leakage is small here.

## Slide 15: All 199,011 variants: SP-SVM above the linear models, ranking best

Now all 199,011 clean variants, at the natural class ratio of about thirty percent pathogenic, on fifteen gene-disjoint folds with about a hundred and sixty thousand training variants each. That is twenty times the training data of the subsample, and it needed a Colab runtime: one SP-SVM fold took about 2.5 hours, one RBF SVM fold about 9 minutes. With balanced class weights, SP-SVM reaches 94.84 percent, above logistic regression on all fifteen folds by 0.24 points. The RBF SVM gains from the extra data too and is now level with SP-SVM in balanced accuracy, but it ranks clearly worse: a ROC-AUC of 0.9800 against 0.9877, on every fold. The linear models do not gain from more data.

## Slide 16: Without class weights, the RBF-SVM's lead is a threshold effect

Without class weights the picture changed at first: the RBF SVM was 0.14 points ahead of SP-SVM at the default threshold. Since SP-SVM ranks better, I tested whether that is only a matter of where the threshold sits. Each model picks its threshold on its own training fold, from out-of-fold scores: either the prior rule, a Platt probability above the training share of pathogenic variants, or the threshold with the best training balanced accuracy. With either rule SP-SVM and the RBF SVM are level, +0.09 and −0.02 points, not significant, and SP-SVM stays above the linear models. So the gap was a default-threshold effect. Balanced class weights do as well as these thresholds for the linear models and slightly better for the kernel methods, which is why the main all-variant comparison uses them.

## Slide 17: No predictor scores: 300 annotations, groups found automatically

One more question: what if we drop every predictor score and use many plain annotations instead? I built a second feature set of 322 measured or curated annotations, with no other model's output: population frequencies for every cohort and population, conservation statistics, UniProt protein features, regulatory elements and properties of the amino-acid change. With 300 of them, logistic regression reaches 92.87 percent, the RBF SVM 92.34, and the SP-SVM with two automatically found groups 93.05. So the two-dimensional map is again as good as the full linear model and better than the RBF SVM. But everything stays about 1.6 to 1.9 points below the 29 features with the eight predictors. Adding those eight predictors to the 300 annotations brings the one-stage SP-SVM back to 94.74 percent.

The groups here were found automatically, inside every training fold, from how features correlate and how they are missing together. With five groups they recover the hand-made families with an adjusted Rand index of 0.74, and they are stable across folds. With two groups the algorithm splits population frequency from everything else, a split I had not tried, and it is the best design at 300 features.

## Slide 18: Grouping rules: none beats the hand-made split, or a random one

The groups so far were made by hand. Can a rule that sees only the training fold make them, with the number or size of the groups set by the user? I tried four similarities, correlation, missingness, both, and a supervised interaction score, with two or three groups or at most ten or fifteen features per group, and compared each with random partitions of the same shape. No rule beats conservation first and then frequency with the predictors: the best is +0.02 points on the second subsample, not significant. No rule ever finds that partition: correlation puts the predictors with conservation, because they are built from alignments. And no rule differs from random partitions of the same shape. So on these features the grouping decides what the map shows, not how accurate it is.

## Slide 19: Dynamic clustering (DC-KNN) finds the families, not a better split

One more idea, from a paper I presented: DC-KNN by Sabri and colleagues, 2024. They use dynamic clustering with adaptive distances to find hidden subgroups inside each class; every cluster gets its own weights on the variables, so it can be tight in some and loose in others. I used the same machinery on the features: each feature is described by its correlations with all the others, of values and of missingness. With three groups it finds exactly conservation, allele frequency and the predictors in 13 of fifteen folds; the earlier rules found that in at most 5 of fifteen. The panel on the left shows why: each group is held together by a different part of the profile, often by what its members do not correlate with. Inside conservation-then-the-rest, the compact version separates frequency from the predictors in 15 of fifteen folds. The paper's own objective did not work for features: its prototypes run far outside the data, and it isolates single features. And again no clustering beats the hand-made split: the best is +0.06 points, not significant, and none beats random partitions of the same shape. With the 300 annotations without predictor scores the picture is the same: every clustering rule is level with logistic regression and with random partitions of the same shape. So dynamic clustering reveals the families, but the best stages merge two of them, a supervised choice that clustering alone does not make.

## Slide 20: What the results show, and what they do not

What the results show: a two-dimensional map keeps the accuracy of the full models on ClinVar missense variants, under gene-disjoint evaluation, with every choice made inside the training folds, and it holds on independent subsamples. What they do not show: that the map helps an analyst, which I did not measure; that the sequential build beats a one-shot projection, which it does not here; accuracy on variants from other sources, since ClinVar labels are noisy and partly circular; and anything about variants of uncertain significance, which have no ground truth, so I dropped that map.

## Slide 21: Conclusion

To conclude: a two-stage SP-SVM classifies ClinVar missense variants at 94.62 percent balanced accuracy with a ROC-AUC of 0.988, as well as the full-feature models, from a map you can draw. Fewer, larger stages and an explicit missing-value indicator matter more than any other design choice, and the sequential build earns its place through the view, not the score. Thank you; I'm happy to take questions.
