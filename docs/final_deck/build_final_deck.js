// Final presentation deck (full version, 21 slides): docs/SPSVM_final_presentation.pptx and its speaker notes docs/final_presentation_notes.md.
// Every number comes from docs/final_deck/numbers.json, written by scripts/make_final_tables.py (deck_numbers) from results/final_*, fullk_*, thr_*, wide_* and grouping_* (incl. grouping_*_dc_*).
// Run from the project root:
//   NODE_PATH=<dir with pptxgenjs>:<dir with react, react-dom, react-icons, sharp> node docs/final_deck/build_final_deck.js <path to pptx skill>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const { FaBalanceScale, FaEyeSlash, FaSyncAlt, FaCheckCircle, FaExclamationTriangle } = require("react-icons/fa");

const SKILL = process.argv[2];
const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
const ROOT = path.resolve(__dirname, "..", "..");
const FIG = (f) => path.join(ROOT, "figures", f);
const N = JSON.parse(fs.readFileSync(path.join(__dirname, "numbers.json"), "utf8"));
const M = N.methods;

const THEME = {
  name: "SP-SVM Final",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1B1B", lt1: "FCFCFB", dk2: "14213D", lt2: "EEF2F7",
    accent1: "EB6834", accent2: "2A78D6", accent3: "1BAF7A", accent4: "52514E",
    accent5: "FBE3D8", accent6: "C9D6EA", hlink: "2A78D6", folHlink: "6250D6",
  },
};
// Presentation date: 17 December 2026 (confirmed by the author on 13 Dec).
const DATE = "17 December 2026";
const FOOTER = "CMP730 Pattern Classification · Doruk Topcu · SP-SVM final presentation";

// ---------------------------------------------------------------- number helpers
const f1 = (x) => Number(x).toFixed(1);
const f2 = (x) => Number(x).toFixed(2);
const f3 = (x) => Number(x).toFixed(3);
const f4 = (x) => Number(x).toFixed(4);
const pp = (p) => (p === null || p === undefined ? "" : p < 0.001 ? "p < 0.001" : `p = ${Number(p).toFixed(3)}`);
const sg = (d) => (d > 0 ? "+" : d < 0 ? "−" : "±") + Math.abs(d).toFixed(2);
const ba = (k) => f2(M[k].ba);
const auc = (k) => f4(M[k].auc);
const R = N.robust, CAL = N.calib, T = N.timing, D = N.data;
const W = N.wide || {}, WG = N.wide_groups || {};
const wba = (k) => (W[k] ? f2(W[k].ba) : "–");
const FK = N.fullk || {}, FT = N.fullk_tests || {}, TH = N.thr || {}, TT = N.thr_tests || {}, G = N.grouping || {};
const GM = G["10k_seed0"] ? G["10k_seed0"].rows : {}, GR = G["10k_seed21_disjoint"] ? G["10k_seed21_disjoint"].rows : {};
const DC = N.dc || {}, DM = DC["10k_seed0"] ? DC["10k_seed0"].rows : {}, DR = DC["10k_seed21_disjoint"] ? DC["10k_seed21_disjoint"].rows : {};
const DW = DC["10k_seed0_k300"] ? DC["10k_seed0_k300"].rows : {}, DWR = DC["10k_seed21_disjoint_k300"] ? DC["10k_seed21_disjoint_k300"].rows : {};
const isDC = (k) => /^dc[sc]?_/.test(k);
const of15 = (share) => Math.round(share * 15);
const dcPrevMax = () => Math.max(...[DM, DR].flatMap((g) => Object.entries(g).filter(([k]) => k.startsWith("auto_")).map(([, r]) => of15(r.share_3fam || 0))));
const dcBest = () => Math.max(...[DM, DR].flatMap((g) => Object.entries(g).filter(([k]) => isDC(k) && g[k].d !== null).map(([, r]) => r.d)));
const hours = (s) => (s / 3600).toFixed(1), mins = (s) => Math.round(s / 60);
const robustRows = [["10k_seed21_disjoint", "disjoint 10k #1"], ["10k_seed22_disjoint", "disjoint 10k #2"], ["10k_seed23_disjoint", "disjoint 10k #3"], ["30k_seed0", "30k"]].filter(([k]) => R[k]);
const robustGap = robustRows.map(([k]) => R[k].sp_main.ba - R[k].rbf_svm.ba);
const ratio = (a, b) => Math.round(T[a].fit / T[b].fit);
const orderRange = () => {
  const ks = Object.keys(M).filter((k) => k.startsWith("d3_order_") && !["d3_order_random", "d3_order_greedy"].includes(k));
  const v = ks.map((k) => M[k].ba);
  return [Math.min(...v), Math.max(...v)];
};

// ---------------------------------------------------------------- speaker notes
const NOTES = {
  agenda: "The talk has six parts: the problem and the idea of the method; the data and the audit of the predictors; the evaluation protocol; the results on the main subsample; how far they hold, up to all clean variants; and three studies beyond the proposal, before the limits and the conclusion.",
  cover: "Hello, I'm Doruk. My project asks one question: can we classify disease-causing genetic variants with a model whose decision you can look at, a two-dimensional map built one group of evidence at a time, without giving up accuracy? I'll cover the problem, the data, the method, and then the results, including what did not work.",
  problem: "A missense variant changes one amino acid in a protein, and the question is whether that change causes disease. In ClinVar, the main public database, about 2.4 million germline variants are of uncertain significance, more than all definite classifications together.\n\nComputational predictors help, but guidelines count them only as supporting evidence. They return one number with no view of the evidence, ensembles count the same evidence twice, and many were trained on ClinVar or HGMD labels, so testing them on ClinVar is circular. My goal is therefore not a higher score. It is a decision you can inspect, and an honest measurement of what that costs.",
  idea: "The Sequential Projection SVM goes one evidence group at a time. Stage one takes the conservation features, trains an RBF SVM, and turns each variant into a point: the SVM score, and a second, linear direction. Stage two takes that point together with the next group, trains a new SVM, and again outputs two numbers. After the last stage a final classifier draws the boundary on the map.\n\nTwo details keep it honest. The scores passed between stages are out-of-fold, computed by models that did not see the variant, with folds split by gene. And the final classifier is a logistic regression, which I'll come back to.",
  data: `The data are my own ClinVar download of 23 October 2026: germline missense single-nucleotide variants, benign to pathogenic, at least one star. I annotated them with OpenCRAVAT using 184 annotators and linked the labels back by input line. Then one cleaning standard: drop unannotated and repeated rows, risk-allele-only labels, zero-star rows, and every variant that is not missense on the primary transcript. ${D.clean.toLocaleString("en-US")} variants remain, ${D.P.toLocaleString("en-US")} pathogenic, in ${D.genes.toLocaleString("en-US")} genes.\n\nThe features form three groups: conservation, allele frequency and eight protein predictors. One fact shapes everything later: the whole allele-frequency group is missing for ${D.A_miss_P} percent of pathogenic variants but ${D.A_miss_B} percent of benign ones.`,
  audit: "Before using any predictor, I read its paper for the labels it was trained on. Six were trained on ClinVar or HGMD labels, among them REVEL and ClinPred: removed. Four have other disease-label supervision or use removed tools as inputs: held out. Eight are kept: SIFT, PROVEAN, MutationAssessor, LRT, EVE, ESM1b, PrimateAI and AlphaMissense. A limit: for several kept tools I read only the abstract, and ClinVar submitters use some of them as evidence, which no filter can remove.",
  protocol: `Every number today comes from one protocol. The main subsample has ten thousand clean variants from ${D.main_genes.toLocaleString("en-US")} genes, five thousand per class. Folds are gene-disjoint, five folds times three repeats, so a test gene is never seen in training. Every setting that is selected, the partition, the order, C and gamma, is chosen by an inner cross-validation inside the training fold. Methods are compared on the same fifteen folds with paired Wilcoxon tests and Holm correction. Then I repeat the main comparison on three more subsamples that share no variant with the first, on thirty thousand variants, and on all ${D.clean.toLocaleString("en-US")} clean variants.`,
  map: `This is the map for one test fold: ${D.map_n.toLocaleString("en-US")} variants from genes the model never saw. After conservation alone, on the left, the classes overlap: the sign of the stage score gives ${f1(D.map_ba1)} percent balanced accuracy. After the second stage, with allele frequency and the protein predictors, benign variants move left and spread downwards, pathogenic ones gather top right, and the dashed line is the final boundary: ${f1(D.map_ba2)} percent. ${D.map_fixed} variants of this fold moved to the right side, ${D.map_broken} to the wrong side; the panel on the right shows ten of them. The two coordinates correlate at ${D.map_corr2}: the map is closer to a bent line than a full plane.`,
  results: `Here are the main numbers on the same fifteen folds. The two-stage SP-SVM reaches ${ba("sp_main")} percent balanced accuracy and a ROC-AUC of ${f3(M.sp_main.auc)}. The RBF SVM on all 29 features is ${f2(-M.rbf_svm.d_ba)} points lower, with Holm ${pp(M.rbf_svm.p_ba)}, and ranks worse. Logistic regression and the linear SVM are level with it. ${M.rbf_svm_tuned ? `Tuning the RBF SVM by nested CV gives ${ba("rbf_svm_tuned")}.` : ""} So the main goal of the proposal, closing the gap to the full RBF SVM with a two-dimensional map, is met on this data.`,
  lowdim: `How does it compare with other ways to get to two dimensions? PCA loses more than two points, PLS about one, Fisher's direction 0.7, and keeping the best two or three features loses two to three points. But one baseline is as good: projecting all features onto two linear SVM directions at once, with the same logistic final classifier, gives ${ba("oneshot2_logreg")} percent and the same ROC-AUC. On these features one linear direction already carries nearly everything. So the sequential build does not buy accuracy. What it buys is the stage-by-stage view you saw on the map.`,
  ablations: `These are the six design choices of the proposal, each against its reference on the same folds; filled dots survive Holm correction. Missing values matter most: without the missing-value indicators the model loses ${f2(-M.d5_main_no_indicator.d_ba)} to ${f2(-M.d5_3stage_no_indicator.d_ba)} points, and skipping a stage whose group is missing loses ${f2(-M.d5_3stage_skip_group.d_ba)}, because a skipped point cannot say that the data were missing. More stages cost accuracy. Linear stages cost a little. Cross-fitting, the residual or orthogonal second axis, more coordinates and the group order change balanced accuracy by less than the fold-to-fold noise.`,
  stages: `The number of stages and the map dimension. A third or fourth coordinate changes nothing, for two or three stages. The number of stages does matter: one stage gives ${ba("d6_1stage")}, two ${ba("sp_main")}, three ${ba("sp_3stage")} and six ${ba("d6_6stage_halves")}. Every stage compresses its input to two numbers, so splitting evidence that works together loses information. The inner loop, choosing among partitions inside each training fold, always kept conservation first and allele frequency with the protein predictors together.`,
  robust: `Does it hold beyond one subsample? On three more ten-thousand-variant subsamples that share no variant with the first, and on thirty thousand variants, the two-stage SP-SVM is between ${f2(Math.min(...robustGap))} and ${f2(Math.max(...robustGap))} points from the RBF SVM and level with the linear models, and three stages are always below two. Random instead of gene-disjoint folds would add only ${N.leak.sp_main ? f2(N.leak.sp_main - M.sp_main.ba) : "a few tenths of a"} points, so gene leakage is small here.`,
  wide: W["lr@300"] ? `One more question: what if we drop every predictor score and use many plain annotations instead? I built a second feature set of 322 measured or curated annotations, with no other model's output: population frequencies for every cohort and population, conservation statistics, UniProt protein features, regulatory elements and properties of the amino-acid change. With 300 of them, logistic regression reaches ${wba("lr@300")} percent, the RBF SVM ${wba("rbf_svm@300")}, and the SP-SVM with two automatically found groups ${wba("sp_auto2@300")}. So the two-dimensional map is again as good as the full linear model and better than the RBF SVM. But everything stays about ${f1(M.sp_main.ba - W["sp_auto2@300"].ba)} to ${f1(M.sp_main.ba - W["sp_auto5@300"].ba)} points below the 29 features with the eight predictors.${W["sp_1stage+pred@300"] ? ` Adding those eight predictors to the 300 annotations brings the one-stage SP-SVM back to ${wba("sp_1stage+pred@300")} percent.` : ""}\n\nThe groups here were found automatically, inside every training fold, from how features correlate and how they are missing together. With five groups they recover the hand-made families with an adjusted Rand index of ${WG["sp_auto5@300"] ? f2(WG["sp_auto5@300"].ari) : "-"}, and they are stable across folds. With two groups the algorithm splits population frequency from everything else, a split I had not tried, and it is the best design at 300 features.` : "",
  calib: `Two practical checks. Probabilities: with the logistic final classifier, SP-SVM has the best-calibrated probabilities of all methods, a Brier score of ${CAL.sp_main ? f3(CAL.sp_main.brier) : "-"} and an expected calibration error of ${CAL.sp_main ? f3(CAL.sp_main.ece) : "-"}, just ahead of logistic regression. The version in my proposal, an RBF final classifier with Platt scaling, has the worst Brier score: Platt scaling is monotone, so it cannot fix a weak ranking. Cost: SP-SVM is slow. ${T.sp_main ? `A two-stage fit takes ${f2(T.sp_main.fit)} seconds on eight thousand variants, about ${ratio("sp_main", "linear_svm")} times a linear SVM and ${ratio("sp_main", "rbf_svm")} times an RBF SVM.` : ""}${FK.sp_main_balanced ? ` On all ${D.clean.toLocaleString("en-US")} variants one fit took about ${hours(FK.sp_main_balanced.fit)} hours, against seconds for the linear models.` : ""}`,
  allvar: FK.sp_main_balanced ? `Now all ${D.clean.toLocaleString("en-US")} clean variants, at the natural class ratio of about thirty percent pathogenic, on fifteen gene-disjoint folds with about a hundred and sixty thousand training variants each. That is twenty times the training data of the subsample, and it needed a Colab runtime: one SP-SVM fold took about ${hours(FK.sp_main_balanced.fit)} hours, one RBF SVM fold about ${mins(FK.rbf_svm_balanced.fit)} minutes. With balanced class weights, SP-SVM reaches ${f2(FK.sp_main_balanced.ba)} percent, above logistic regression on all fifteen folds by ${f2(FT["balanced:balanced_accuracy:sp_main_balanced:logistic_regression_balanced"].d)} points. The RBF SVM gains from the extra data too and is now level with SP-SVM in balanced accuracy, but it ranks clearly worse: a ROC-AUC of ${f4(FK.rbf_svm_balanced.auc)} against ${f4(FK.sp_main_balanced.auc)}, on every fold. The linear models do not gain from more data.` : "",
  thresholds: TH["sp_main@prior"] ? `Without class weights the picture changed at first: the RBF SVM was ${f2(-TT["rule_default:sp_main:rbf_svm"].d)} points ahead of SP-SVM at the default threshold. Since SP-SVM ranks better, I tested whether that is only a matter of where the threshold sits. Each model picks its threshold on its own training fold, from out-of-fold scores: either the prior rule, a Platt probability above the training share of pathogenic variants, or the threshold with the best training balanced accuracy. With either rule SP-SVM and the RBF SVM are level, ${sg(TT["rule_prior:sp_main:rbf_svm"].d)} and ${sg(TT["rule_ba_max_train:sp_main:rbf_svm"].d)} points, not significant, and SP-SVM stays above the linear models. So the gap was a default-threshold effect. Balanced class weights do as well as these thresholds for the linear models and slightly better for the kernel methods, which is why the main all-variant comparison uses them.` : "",
  grouping: GM.sp_main ? `The groups so far were made by hand. Can a rule that sees only the training fold make them, with the number or size of the groups set by the user? I tried four similarities, correlation, missingness, both, and a supervised interaction score, with two or three groups or at most ten or fifteen features per group, and compared each with random partitions of the same shape. No rule beats conservation first and then frequency with the predictors: the best is ${sg(Math.max(...Object.values(GR).filter((r) => r.d !== null).map((r) => r.d)))} points on the second subsample, not significant. No rule ever finds that partition: correlation puts the predictors with conservation, because they are built from alignments. And no rule differs from random partitions of the same shape. So on these features the grouping decides what the map shows, not how accurate it is.` : "",
  dc: DM.dc_k3_b4 ? `One more idea, from a paper I presented: DC-KNN by Sabri and colleagues, 2024. They use dynamic clustering with adaptive distances to find hidden subgroups inside each class; every cluster gets its own weights on the variables, so it can be tight in some and loose in others. I used the same machinery on the features: each feature is described by its correlations with all the others, of values and of missingness. With three groups it finds exactly conservation, allele frequency and the predictors in ${of15(DM.dc_k3_b4.share_3fam)} of fifteen folds; the earlier rules found that in at most ${dcPrevMax()} of fifteen. The panel on the left shows why: each group is held together by a different part of the profile, often by what its members do not correlate with. Inside conservation-then-the-rest, the compact version separates frequency from the predictors in ${of15(DM.dcc_main_n2_b4.share_AP)} of fifteen folds. The paper's own objective did not work for features: its prototypes run far outside the data, and it isolates single features. And again no clustering beats the hand-made split: the best is ${sg(dcBest())} points, not significant, and none beats random partitions of the same shape.${DW.dc_k2 ? " With the 300 annotations without predictor scores the picture is the same: every clustering rule is level with logistic regression and with random partitions of the same shape." : ""} So dynamic clustering reveals the families, but the best stages merge two of them, a supervised choice that clustering alone does not make.` : "",
  limits: "What the results show: a two-dimensional map keeps the accuracy of the full models on ClinVar missense variants, under gene-disjoint evaluation, with every choice made inside the training folds, and it holds on independent subsamples. What they do not show: that the map helps an analyst, which I did not measure; that the sequential build beats a one-shot projection, which it does not here; accuracy on variants from other sources, since ClinVar labels are noisy and partly circular; and anything about variants of uncertain significance, which have no ground truth, so I dropped that map.",
  close: `To conclude: a two-stage SP-SVM classifies ClinVar missense variants at ${ba("sp_main")} percent balanced accuracy with a ROC-AUC of ${f3(M.sp_main.auc)}, as well as the full-feature models, from a map you can draw. Fewer, larger stages and an explicit missing-value indicator matter more than any other design choice, and the sequential build earns its place through the view, not the score. Thank you; I'm happy to take questions.`,
};

// ---------------------------------------------------------------- helpers
async function iconPng(Icon, color = "#FFFFFF") {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Icon, { color, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
async function fit(file, maxW, maxH) {
  const m = await sharp(file).metadata();
  const r = Math.min(maxW / m.width, maxH / m.height);
  return { w: m.width * r, h: m.height * r };
}

const SECTION = { cover: "Opening", agenda: "Opening", problem: "Motivation", idea: "Method", data: "Data", audit: "Data", protocol: "Method", map: "Results", results: "Results",
  lowdim: "Results", ablations: "Results", stages: "Results", calib: "Results", robust: "How far it holds", allvar: "How far it holds", thresholds: "How far it holds",
  wide: "Beyond the proposal", grouping: "Beyond the proposal", dc: "Beyond the proposal", limits: "Closing", close: "Closing" };
const ORDER = ["cover", "agenda", "problem", "idea", "data", "audit", "protocol", "map", "results", "lowdim", "ablations", "stages", "calib", "robust",
  ...(FK.sp_main_balanced ? ["allvar"] : []), ...(TH["sp_main@prior"] ? ["thresholds"] : []), ...(W["lr@300"] ? ["wide"] : []), ...(GM.sp_main ? ["grouping"] : []), ...(DM.dc_k3_b4 ? ["dc"] : []),
  "limits", "close"];

async function build() {
  const OUT = path.join(ROOT, "docs", "SPSVM_final_presentation.pptx");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.title = "Sequential Projection SVM for ClinVar missense variants";
  pres.author = "Doruk Topcu";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;
  const log = [];

  const footer = (color) => [{ text: { text: FOOTER, options: { x: 0.6, y: 6.98, w: 9.5, h: 0.3, fontSize: 10, color, margin: 0 } } }];
  const titlePh = (color) => ({ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.13, h: 0.95, fontSize: 28, bold: true, color, align: "left", valign: "top", margin: 0 }, text: "" } });
  pres.defineSlideMaster({ title: "COVER", background: { color: C.text2 }, objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.5, w: 7.9, h: 2.5, fontSize: 38, bold: true, color: C.background1, align: "left", valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 0.6, y: 4.25, w: 7.9, h: 0.5, fontSize: 20, color: C.accent6, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "byline", type: "body", x: 0.6, y: 4.85, w: 7.9, h: 0.45, fontSize: 16, color: C.background2, margin: 0 }, text: "" } },
  ] });
  pres.defineSlideMaster({ title: "CONTENT", background: { color: C.background1 }, objects: [titlePh(C.text2), ...footer(C.accent4)],
    slideNumber: { x: 12.23, y: 6.98, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right", margin: 0 } });
  pres.defineSlideMaster({ title: "CLOSING", background: { color: C.text2 }, objects: [titlePh(C.background1), ...footer(C.accent6)],
    slideNumber: { x: 12.23, y: 6.98, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6, align: "right", margin: 0 } });

  const card = (s, x, y, w, h, fill, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name });
  const text = (s, t, opts) => s.addText(t, { isTextBox: true, margin: 0, ...opts });
  const hdr = (t, align = "left") => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align } });
  const cell = (t, hi, align = "left") => ({ text: t, options: { bold: hi, fill: { color: hi ? THEME.colors.accent5 : THEME.colors.lt1 }, align } });
  const TBL = { fontSize: 13, fontFace: "Calibri", color: C.text1, border: { type: "solid", pt: 0.5, color: "D5DCE4" }, valign: "middle" };
  const slideFor = (id, master) => pres.addSlide({ masterName: master, sectionTitle: SECTION[id] });
  const title = (s, t) => { s.addText(t, { placeholder: "title" }); log.push({ title: t }); };
  const note = (s, id) => { s.addNotes(NOTES[id]); log[log.length - 1].notes = NOTES[id]; };
  const image = async (s, f, x, y, maxW, maxH, alt, name, align = "center") => {
    if (!fs.existsSync(FIG(f))) {
      console.warn("missing figure", f);
      text(s, `[figure ${f} not built yet]`, { x, y, w: maxW, h: 0.5, fontSize: 14, color: "C00000", objectName: name });
      return { w: maxW, h: 0.5 };
    }
    const { w, h } = await fit(FIG(f), maxW, maxH);
    const xx = align === "center" ? x + (maxW - w) / 2 : x;
    s.addImage({ path: FIG(f), x: xx, y, w, h, altText: alt, objectName: name });
    return { w, h };
  };
  const stat = (s, big, small, x, y, w, col, name, size = 30) => {
    text(s, big, { x, y, w, h: 0.62, fontFace: "Cambria", fontSize: size, bold: true, color: col, objectName: `${name} stat` });
    text(s, small, { x, y: y + 0.64, w, h: 0.9, fontSize: 14, color: C.text1, valign: "top", objectName: `${name} text` });
  };
  const src = (s, t, y = 6.55) => text(s, t, { x: 0.6, y, w: 12.13, h: 0.3, fontSize: 10, color: C.accent4, objectName: "Source" });

  const SL = {};

  SL.cover = async () => {
    const s = slideFor("cover", "COVER");
    title(s, "Sequential Projection SVM: an inspectable 2D classifier for ClinVar missense variants");
    s.addText("CMP730 Pattern Classification · Final presentation", { placeholder: "subtitle" });
    s.addText(`Doruk Topcu · Hacettepe University · ${DATE}`, { placeholder: "byline" });
    card(s, 8.95, 1.45, 3.85, 3.75, C.background1, "Map card");
    await image(s, "final_map_cover.png", 9.07, 1.57, 3.61, 3.1, "Final 2D map of held-out variants: benign (blue) bottom left, pathogenic (orange) top right, with the decision boundary", "Cover map");
    text(s, "Held-out variants on the learned 2D map", { x: 9.07, y: 4.78, w: 3.61, h: 0.3, fontSize: 11, color: C.accent4, align: "center", objectName: "Map caption" });
    note(s, "cover");
  };

  SL.problem = async () => {
    const s = slideFor("problem", "CONTENT");
    title(s, "Most variants have no answer, and a score is not enough");
    [["2.42 M", "variants of uncertain significance", true], ["0.45 M", "pathogenic or likely pathogenic", false], ["1.51 M", "benign or likely benign", false]].forEach(([num, label, hi], i) => {
      const x = 0.6 + i * 4.165;
      card(s, x, 1.4, 3.8, 1.4, hi ? C.text2 : C.background2, `Stat card ${i + 1}`);
      text(s, num, { x: x + 0.3, y: 1.5, w: 1.95, h: 1.2, fontFace: "Cambria", fontSize: 32, bold: true, color: hi ? C.accent1 : C.text2, valign: "middle", objectName: `Stat ${i + 1}` });
      text(s, label, { x: x + 2.2, y: 1.5, w: 1.5, h: 1.2, fontSize: 14, color: hi ? C.background1 : C.text1, valign: "middle", objectName: `Stat label ${i + 1}` });
    });
    const reasons = [[FaBalanceScale, C.accent1, "Weak evidence", "Guidelines count computational scores only as supporting evidence (ACMG/AMP PP3/BP4)."],
      [FaEyeSlash, C.accent2, "A black box", "One number, no view of which evidence drove it; ensembles count evidence twice."],
      [FaSyncAlt, C.accent3, "Circularity", "Many tools were trained on ClinVar or HGMD labels: 6 of the 18 predictors in these data."]];
    for (let i = 0; i < 3; i++) {
      const [Icon, col, head, body] = reasons[i];
      const x = 0.6 + i * 4.165;
      card(s, x, 3.1, 3.8, 2.3, C.background2, `Reason card ${i + 1}`);
      s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 3.3, w: 0.6, h: 0.6, fill: { color: col }, line: { color: col }, objectName: `Icon circle ${i + 1}` });
      s.addImage({ data: await iconPng(Icon), x: x + 0.39, y: 3.44, w: 0.32, h: 0.32, altText: head, objectName: `Icon ${i + 1}` });
      text(s, head, { x: x + 1.0, y: 3.3, w: 2.6, h: 0.6, fontSize: 18, bold: true, color: C.text2, valign: "middle", objectName: `Reason head ${i + 1}` });
      text(s, body, { x: x + 0.25, y: 4.05, w: 3.3, h: 1.2, fontSize: 14, color: C.text1, valign: "top", objectName: `Reason body ${i + 1}` });
    }
    card(s, 0.6, 5.6, 12.13, 0.65, C.text2, "Goal band");
    text(s, [{ text: "Goal: ", options: { bold: true, color: C.accent1 } }, { text: "a decision you can inspect, and an honest measure of what it costs in accuracy.", options: { bold: true, color: C.background1 } }],
      { x: 0.9, y: 5.6, w: 11.6, h: 0.65, fontSize: 18, valign: "middle", objectName: "Goal" });
    src(s, "ClinVar, germline, all variant types, Oct 2026 · Richards et al., Genet Med 2015 · Grimm et al., Hum Mutat 2015 · own audit of 18 predictors");
    note(s, "problem");
  };

  SL.idea = async () => {
    const s = slideFor("idea", "CONTENT");
    title(s, "SP-SVM folds one evidence group at a time into a 2D point");
    await image(s, "report_model_flow.png", 0.6, 1.35, 7.4, 4.85, "SP-SVM flow: each stage turns the previous 2D point and the next feature group into a new 2D point; a final classifier works on the last map", "Model flow");
    text(s, "Drawn with the three stages of the proposal; the main design has two: C, then A+P together.", { x: 0.6, y: 6.25, w: 7.4, h: 0.3, fontSize: 11, color: C.accent4, align: "center", objectName: "Flow caption" });
    const items = [["Stage t", "input = previous point + next feature group, imputed with missing indicators, standardised"],
      ["Two numbers out", "RBF-SVM score f(a) and a linear-SVM direction w'a"],
      ["Honest scores", "scores passed on are out-of-fold (5 folds, split by gene)"],
      ["Final classifier", "logistic regression on the last 2D point"]];
    items.forEach(([h, b], i) => {
      const y = 1.45 + i * 1.22;
      card(s, 8.3, y, 4.43, 1.08, C.background2, `Idea card ${i + 1}`);
      text(s, h, { x: 8.5, y: y + 0.1, w: 4.0, h: 0.35, fontSize: 16, bold: true, color: C.text2, objectName: `Idea head ${i + 1}` });
      text(s, b, { x: 8.5, y: y + 0.45, w: 4.0, h: 0.6, fontSize: 13, color: C.text1, valign: "top", objectName: `Idea body ${i + 1}` });
    });
    note(s, "idea");
  };

  SL.data = async () => {
    const s = slideFor("data", "CONTENT");
    title(s, `${D.clean.toLocaleString("en-US")} clean ClinVar missense variants, three evidence groups`);
    const steps = [["209,792", "ClinVar download, 23 Oct 2026", C.text2], ["209,640", "annotated by OpenCRAVAT (184 annotators)", C.accent2], [D.clean.toLocaleString("en-US"), "after the cleaning standard (missense on the primary transcript, ≥1 star, one row per variant)", C.accent1]];
    steps.forEach(([n, l, col], i) => {
      const y = 1.45 + i * 1.3;
      text(s, n, { x: 0.6, y, w: 2.9, h: 0.7, fontFace: "Cambria", fontSize: 34, bold: true, color: col, objectName: `Funnel number ${i + 1}` });
      text(s, l, { x: 3.5, y: y + 0.05, w: 3.7, h: 1.1, fontSize: 14, color: C.text1, valign: "top", objectName: `Funnel label ${i + 1}` });
    });
    text(s, `${D.P.toLocaleString("en-US")} pathogenic · ${D.B.toLocaleString("en-US")} benign · ${D.genes.toLocaleString("en-US")} genes`, { x: 0.6, y: 5.35, w: 6.6, h: 0.4, fontSize: 15, bold: true, color: C.text2, objectName: "Clean counts" });
    const groups = [["C", "Conservation", "9 features: GERP++, PhastCons, PhyloP, SiPhy"], ["A", "Allele frequency", "12 features: gnomAD v2–v4, All of Us, Regeneron, ALFA, 1000G, ESP, UK10K"], ["P", "Protein predictors", "8 audited: SIFT, PROVEAN, MutationAssessor, LRT, EVE, ESM1b, PrimateAI, AlphaMissense"]];
    groups.forEach(([k, h, b], i) => {
      const y = 1.45 + i * 1.12;
      card(s, 7.55, y, 5.18, 0.98, C.background2, `Group card ${i + 1}`);
      text(s, k, { x: 7.7, y, w: 0.6, h: 0.98, fontFace: "Cambria", fontSize: 30, bold: true, color: C.accent1, valign: "middle", objectName: `Group key ${i + 1}` });
      text(s, [{ text: h + "\n", options: { bold: true, color: C.text2, fontSize: 15 } }, { text: b, options: { color: C.text1, fontSize: 12 } }], { x: 8.35, y: y + 0.08, w: 4.25, h: 0.85, valign: "top", objectName: `Group text ${i + 1}` });
    });
    card(s, 7.55, 4.9, 5.18, 1.3, C.text2, "Missing card");
    text(s, [{ text: `${D.A_miss_P}% vs ${D.A_miss_B}%`, options: { bold: true, color: C.accent1, fontSize: 26, fontFace: "Cambria", breakLine: true } },
      { text: "of pathogenic vs benign variants miss the whole allele-frequency group", options: { color: C.background1, fontSize: 13 } }], { x: 7.8, y: 4.95, w: 4.75, h: 1.2, valign: "middle", objectName: "Missing text" });
    src(s, "OpenCRAVAT 3.2.3, hg38, MANE primary transcript · labels from the download, joined by input line · details: final report, Section 2");
    note(s, "data");
  };

  SL.audit = async () => {
    const s = slideFor("audit", "CONTENT");
    title(s, "Predictors trained on ClinVar labels were removed before modelling");
    const cols = [["6", "removed", "trained on ClinVar or HGMD labels", "REVEL · VEST · BayesDel · ClinPred · MetaRNN · VARITY", C.accent1],
      ["4", "held out", "other disease-label supervision, or removed tools as inputs", "MetaSVM · MetaLR · PolyPhen-2 · CADD", C.accent4],
      ["8", "kept", "no disease-label training found", "SIFT · PROVEAN · MutationAssessor · LRT · EVE · ESM1b · PrimateAI · AlphaMissense", C.accent3]];
    cols.forEach(([n, h, why, names, col], i) => {
      const x = 0.6 + i * 4.165;
      card(s, x, 1.5, 3.8, 3.9, C.background2, `Audit card ${i + 1}`);
      text(s, n, { x: x + 0.35, y: 1.7, w: 1.1, h: 0.95, fontFace: "Cambria", fontSize: 52, bold: true, color: col, objectName: `Audit number ${i + 1}` });
      text(s, h, { x: x + 1.5, y: 1.85, w: 2.1, h: 0.6, fontSize: 22, bold: true, color: C.text2, valign: "middle", objectName: `Audit head ${i + 1}` });
      text(s, why, { x: x + 0.35, y: 2.8, w: 3.1, h: 0.8, fontSize: 14, color: C.text1, valign: "top", objectName: `Audit why ${i + 1}` });
      text(s, names, { x: x + 0.35, y: 3.65, w: 3.1, h: 1.6, fontSize: 14, bold: true, color: C.text2, valign: "top", objectName: `Audit names ${i + 1}` });
    });
    text(s, "Each tool's training data checked in its paper (17 papers; methods read for 10). Limit: ClinVar submitters use some kept tools as evidence, which no feature filter removes.", { x: 0.6, y: 5.65, w: 12.13, h: 0.7, fontSize: 15, color: C.text1, valign: "top", objectName: "Audit note" });
    note(s, "audit");
  };

  SL.protocol = async () => {
    const s = slideFor("protocol", "CONTENT");
    title(s, "One protocol for every number: gene-disjoint, nested, paired");
    await image(s, "final_eval_protocol.png", 0.6, 1.35, 6.6, 5.1, "Evaluation protocol: gene-disjoint outer folds, nested selection inside training folds, paired tests over 15 folds", "Protocol figure");
    const items = [["10,000", `variants of the main subsample, 5,000 per class, ${D.main_genes.toLocaleString("en-US")} genes`],
      ["5 × 3", "gene-disjoint folds: no test gene is ever seen in training"],
      ["nested", "every selected setting is chosen inside the training fold"],
      ["Wilcoxon + Holm", "paired over the same 15 folds"],
      ["+3 · 30k · all", `disjoint 10k subsamples, 30k variants, all ${D.clean.toLocaleString("en-US")} clean variants`]];
    items.forEach(([b, t], i) => {
      const y = 1.4 + i * 1.0;
      text(s, b, { x: 7.6, y, w: 5.1, h: 0.42, fontFace: "Cambria", fontSize: 20, bold: true, color: i === 1 ? C.accent1 : C.text2, objectName: `Protocol stat ${i + 1}` });
      text(s, t, { x: 7.6, y: y + 0.42, w: 5.1, h: 0.5, fontSize: 13, color: C.text1, valign: "top", objectName: `Protocol text ${i + 1}` });
    });
    note(s, "protocol");
  };

  SL.map = async () => {
    const s = slideFor("map", "CONTENT");
    title(s, "The map: conservation first, then frequency and protein evidence");
    await image(s, "final_map.png", 0.6, 1.3, 12.13, 4.2, "SP-SVM map of one test fold after stage 1 and stage 2, and stage scores of ten variants", "Map figure");
    [[`${f1(D.map_ba1)}% → ${f1(D.map_ba2)}%`, "balanced accuracy after stage 1 → after stage 2, on genes never seen in training", C.accent1],
     [`${D.map_fixed} / ${D.map_broken}`, "variants moved to the right / wrong side by the second stage", C.accent2],
     [`corr ${D.map_corr2}`, "between the two coordinates: a bent ridge more than a plane", C.text2]].forEach(([b, t, col], i) => stat(s, b, t, 0.6 + i * 4.165, 5.45, 3.8, col, `Map ${i + 1}`, 24));
    note(s, "map");
  };

  SL.results = async () => {
    const s = slideFor("results", "CONTENT");
    title(s, "A 2D map matches the models that see all 29 features");
    const rows = [["SP-SVM, 2 stages C | A+P (main)", "2", "sp_main", true], ["SP-SVM, partition by nested CV", "2", "nested_partition_choice", true], ["Linear SVM", "29", "linear_svm", false],
      ["Logistic regression", "29", "logistic_regression", false], ["RBF-SVM", "29", "rbf_svm", false], ...(M.rbf_svm_tuned ? [["RBF-SVM, nested C and γ", "29", "rbf_svm_tuned", false]] : []),
      ["SP-SVM, 3 stages C, A, P (proposal)", "2", "sp_3stage", true], ["PLS-2 + RBF-SVM", "2", "pls2_rbf", false], ["PCA-2 + RBF-SVM", "2", "pca2_rbf", false]];
    s.addTable([[hdr("Method"), hdr("Dim.", "center"), hdr("Bal. acc. (%)", "right"), hdr("ROC-AUC", "right")],
      ...rows.map(([n, d, k, hi]) => [cell(n, hi), cell(d, hi, "center"), cell(`${ba(k)} ± ${f2(M[k].ba_sd)}`, hi, "right"), cell(auc(k), hi, "right")])],
      { x: 0.6, y: 1.4, w: 8.3, colW: [4.0, 0.8, 2.1, 1.4], ...TBL, rowH: 0.44, objectName: "Results table" });
    [[`${ba("sp_main")}%`, "balanced accuracy of the main SP-SVM, ROC-AUC " + f3(M.sp_main.auc), C.accent1],
     [`${sg(-M.rbf_svm.d_ba)} pts`, `over the RBF-SVM on all features (Holm ${pp(M.rbf_svm.p_ba)}); level with the linear models`, C.accent2],
     [`${sg(-M.sp_3stage.d_ba)} pts`, `over the three stages of the proposal (Holm ${pp(M.sp_3stage.p_ba)})`, C.text2]].forEach(([b, t, col], i) => stat(s, b, t, 9.3, 1.4 + i * 1.6, 3.43, col, `Result ${i + 1}`, 28));
    src(s, "Main subsample (10,000 clean variants) · 15 gene-disjoint folds, mean ± sd · paired Wilcoxon tests, Holm-corrected");
    note(s, "results");
  };

  SL.lowdim = async () => {
    const s = slideFor("lowdim", "CONTENT");
    title(s, "Other 2D views lose accuracy, except a one-shot linear projection");
    await image(s, "final_main_results.png", 0.6, 1.3, 7.6, 5.15, "Balanced accuracy and ROC-AUC of all methods", "Results figure", "left");
    [[`−${f2(-M.pca2_rbf.d_ba)} / −${f2(-M.pls2_rbf.d_ba)}`, "points for PCA-2 / PLS-2 + RBF-SVM against the main SP-SVM", C.accent2],
     [`−${f2(-M.svm_rfe_2.d_ba)}`, "points when keeping the best 2 features (SVM-RFE)", C.text2],
     [`${ba("oneshot2_logreg")}%`, "one-shot 2D linear-SVM projection + logistic: as good as SP-SVM. The sequential build adds the view, not accuracy.", C.accent1]].forEach(([b, t, col], i) => stat(s, b, t, 8.55, 1.4 + i * 1.65, 4.18, col, `Lowdim ${i + 1}`, 26));
    note(s, "lowdim");
  };

  SL.ablations = async () => {
    const s = slideFor("ablations", "CONTENT");
    title(s, "Design choices D1–D6: missing values matter most");
    await image(s, "final_ablations.png", 0.6, 1.3, 7.2, 5.2, "Difference in balanced accuracy of every design variant to its reference", "Ablation figure", "left");
    const [lo, hi] = orderRange();
    const msgs = [["D5 missing values", `no indicators ${sg(M.d5_main_no_indicator.d_ba)} to ${sg(M.d5_3stage_no_indicator.d_ba)} pts; skipping a missing group ${sg(M.d5_3stage_skip_group.d_ba)} pts`, C.accent1],
      ["D6 stages", `3 stages ${sg(M.sp_3stage.d_ba)}, 6 stages ${sg(M.d6_6stage_halves.d_ba)} pts; d = 3 or 4: no change`, C.accent2],
      ["D1 stage kernel", `linear stages ${sg(M.d1_main_linear_stages.d_ba)} pts`, C.text2],
      ["D2, D3, D4", `cross-fitting off ${sg(M.d2_main_no_crossfit.d_ba)}; orders ${f2(lo)}–${f2(hi)}%; residual or orthogonal axis ${sg(M.d4_main_residual.d_ba)} / ${sg(M.d4_main_orth.d_ba)}: within the noise`, C.text2]];
    msgs.forEach(([h, b, col], i) => {
      const y = 1.4 + i * 1.28;
      card(s, 8.15, y, 4.58, 1.15, C.background2, `Ablation card ${i + 1}`);
      text(s, h, { x: 8.35, y: y + 0.1, w: 4.2, h: 0.35, fontSize: 15, bold: true, color: col, objectName: `Ablation head ${i + 1}` });
      text(s, b, { x: 8.35, y: y + 0.45, w: 4.2, h: 0.68, fontSize: 12.5, color: C.text1, valign: "top", objectName: `Ablation body ${i + 1}` });
    });
    note(s, "ablations");
  };

  SL.stages = async () => {
    const s = slideFor("stages", "CONTENT");
    title(s, "Fewer, larger stages are better; more coordinates add nothing");
    await image(s, "final_accuracy_vs_d.png", 0.6, 1.35, 7.0, 2.9, "Balanced accuracy and ROC-AUC against the map dimension d", "Dimension figure", "left");
    const rows = [["1 stage (all 29)", "d6_1stage", false], ["2 stages C | A+P (main)", "sp_main", true], ["2 stages C+A | P", "d6_2stage_CA_P", false], ["3 stages C, A, P", "sp_3stage", false], ["6 stages (halves)", "d6_6stage_halves", false]];
    s.addTable([[hdr("Partition of the 29 features"), hdr("Bal. acc. (%)", "right"), hdr("ROC-AUC", "right")], ...rows.map(([n, k, h]) => [cell(n, h), cell(ba(k), h, "right"), cell(auc(k), h, "right")])],
      { x: 0.6, y: 4.45, w: 7.0, colW: [3.8, 1.6, 1.6], ...TBL, rowH: 0.36, objectName: "Stage table" });
    card(s, 8.0, 1.45, 4.73, 4.7, C.text2, "Stage card");
    text(s, [{ text: "Why fewer stages?\n", options: { bold: true, color: C.accent1, fontSize: 20 } },
      { text: "Each stage compresses its input to two numbers. Evidence that works together but sits in different stages is lost before it meets.\n\n", options: { color: C.background1, fontSize: 15 } },
      { text: `Nested choice inside the training folds: ${M.nested_partition_choice.chosen ? "conservation first, frequency with predictors in every fold" : ""}.`, options: { color: C.accent6, fontSize: 14 } }],
      { x: 8.3, y: 1.65, w: 4.2, h: 4.3, valign: "top", objectName: "Stage text" });
    note(s, "stages");
  };

  SL.robust = async () => {
    const s = slideFor("robust", "CONTENT");
    title(s, "The result holds on disjoint subsamples and more data");
    await image(s, "final_robustness.png", 0.6, 1.35, 8.0, 3.2, "Balanced accuracy and ROC-AUC on the main and three disjoint 10k subsamples and on 30k variants", "Robustness figure", "left");
    s.addTable([[hdr("Data set"), hdr("Logistic"), hdr("RBF-SVM"), hdr("SP-SVM 2 st."), hdr("SP-SVM 3 st.")],
      ...[["main 10k", null], ...robustRows].map(([k, lab]) => {
        const g = k === "main 10k" ? { logistic_regression: M.logistic_regression, rbf_svm: M.rbf_svm, sp_main: M.sp_main, sp_3stage: M.sp_3stage } : R[k];
        return [cell(lab || "main 10k", false), ...["logistic_regression", "rbf_svm", "sp_main", "sp_3stage"].map((m) => cell(f2(g[m].ba), m === "sp_main", "right"))];
      })], { x: 0.6, y: 4.7, w: 8.0, colW: [2.4, 1.4, 1.4, 1.4, 1.4], ...TBL, fontSize: 12, rowH: 0.3, objectName: "Robust table" });
    const cards = [];
    if (robustGap.length) cards.push([`${Math.abs(Math.min(...robustGap)) < 0.005 ? "0.00" : sg(Math.min(...robustGap))} to ${sg(Math.max(...robustGap))}`, "points of SP-SVM (2 stages) over the RBF-SVM on the four further data sets; 3 stages always below 2", C.accent2]);
    if (N.leak.sp_main) cards.push([`${sg(N.leak.sp_main - M.sp_main.ba)} pts`, "random instead of gene-disjoint folds (SP-SVM): leakage is small here", C.text2]);
    cards.forEach(([b, t, col], i) => stat(s, b, t, 9.0, 1.45 + i * 2.0, 3.73, col, `Robust ${i + 1}`, 26));
    note(s, "robust");
  };

  SL.wide = async () => {
    const s = slideFor("wide", "CONTENT");
    title(s, "No predictor scores: 300 annotations, groups found automatically");
    await image(s, "final_wide_results_ba.png", 0.6, 1.45, 7.7, 4.9, "Balanced accuracy and ROC-AUC with 100, 200 and 300 features without predictor scores", "Wide figure", "left");
    const cards = [[`${wba("sp_auto2@300")}%`, `SP-SVM, 2 automatic groups, 300 features: level with logistic regression (${wba("lr@300")}), above the RBF-SVM (${wba("rbf_svm@300")})`, C.accent1],
      [`−${f2(M.sp_main.ba - W["sp_auto2@300"].ba)} pts`, W["sp_1stage+pred@300"] ? `below the 29 features with predictors; adding the 8 predictors to the 300 gives ${wba("sp_1stage+pred@300")}%` : "below the main SP-SVM on the 29 features with the 8 protein predictors", C.accent2],
      [`ARI ${WG["sp_auto5@300"] ? f2(WG["sp_auto5@300"].ari) : "–"}`, `5 automatic groups vs the hand-made families; stable across folds (ARI ${WG["sp_auto5@300"] ? f2(WG["sp_auto5@300"].stab) : "–"})`, C.text2]];
    cards.forEach(([b, t, col], i) => stat(s, b, t, 8.6, 1.4 + i * 1.65, 4.13, col, `Wide ${i + 1}`, 26));
    src(s, "322 measured or curated annotations, no predictor scores (final report, Sections 2.6, 3.4, 4.9) · main subsample, same 15 gene-disjoint folds");
    note(s, "wide");
  };

  SL.calib = async () => {
    const s = slideFor("calib", "CONTENT");
    title(s, "Probabilities are calibrated; the price is training time");
    await image(s, "final_reliability.png", 0.6, 1.35, 7.4, 3.4, "Reliability curves of SP-SVM, logistic regression and RBF-SVM with Platt scaling", "Reliability figure", "left");
    const cards = [];
    if (CAL.sp_main) cards.push([`Brier ${f3(CAL.sp_main.brier)}`, `SP-SVM main, ECE ${f3(CAL.sp_main.ece)}: the best calibrated; logistic regression ${f3(CAL.logistic_regression.brier)}, RBF-SVM + Platt ${f3(CAL.rbf_svm_platt.brier)}`, C.accent3]);
    if (CAL.sp_main_rbf_final_platt) cards.push([`Brier ${f3(CAL.sp_main_rbf_final_platt.brier)}`, `RBF final + Platt (the proposal's version): worst Brier, AUC ${f3(CAL.sp_main_rbf_final_platt.auc)}; Platt cannot repair a ranking`, C.accent1]);
    if (T.sp_main) cards.push([`${f2(T.sp_main.fit)} s`, `to fit SP-SVM on 8,000 variants: ${ratio("sp_main", "linear_svm")}× a linear SVM, ${ratio("sp_main", "rbf_svm")}× an RBF-SVM`, C.text2]);
    cards.forEach(([b, t, col], i) => stat(s, b, t, 8.4, 1.4 + i * 1.65, 4.33, col, `Calib ${i + 1}`, 26));
    note(s, "calib");
  };

  SL.limits = async () => {
    const s = slideFor("limits", "CONTENT");
    title(s, "What the results show, and what they do not");
    const cols = [[FaCheckCircle, C.accent3, "Shown", ["A 2D map keeps the accuracy of the full models", "Gene-disjoint, every choice made inside the training folds", `Holds on disjoint subsamples, 30k and all ${D.clean.toLocaleString("en-US")} variants`, "Calibrated probabilities with a logistic final classifier"]],
      [FaExclamationTriangle, C.accent1, "Not shown", ["That the map helps an analyst (not measured)", "That the sequential build beats a one-shot projection (it does not here)", "Accuracy outside ClinVar: noisy, partly circular labels", "Uncertain variants: no ground truth, map dropped"]]];
    for (let i = 0; i < 2; i++) {
      const [Icon, col, head, items] = cols[i];
      const x = 0.6 + i * 6.18;
      card(s, x, 1.5, 5.95, 4.5, C.background2, `Limits card ${i + 1}`);
      s.addShape(pres.shapes.OVAL, { x: x + 0.35, y: 1.8, w: 0.7, h: 0.7, fill: { color: col }, line: { color: col }, objectName: `Icon circle ${i + 1}` });
      s.addImage({ data: await iconPng(Icon), x: x + 0.52, y: 1.97, w: 0.36, h: 0.36, altText: head, objectName: `Icon ${i + 1}` });
      text(s, head, { x: x + 1.25, y: 1.8, w: 4.4, h: 0.7, fontSize: 22, bold: true, color: C.text2, valign: "middle", objectName: `Limits head ${i + 1}` });
      text(s, items.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < items.length - 1, paraSpaceAfter: 10 } })),
        { x: x + 0.35, y: 2.8, w: 5.3, h: 3.1, fontSize: 16, color: C.text1, valign: "top", objectName: `Limits list ${i + 1}` });
    }
    note(s, "limits");
  };

  SL.close = async () => {
    const s = slideFor("close", "CLOSING");
    title(s, "Conclusion");
    const pts = [[`${ba("sp_main")}%`, `balanced accuracy, ROC-AUC ${f3(M.sp_main.auc)}: a 2D map as accurate as the full-feature models`],
      ["2 stages", "fewer, larger stages and explicit missing-value indicators matter most"],
      ["the view", "the sequential build earns its place through the stage-by-stage view, not the score"]];
    pts.forEach(([b, t], i) => {
      const y = 1.5 + i * 1.3;
      text(s, b, { x: 0.6, y, w: 3.4, h: 0.8, fontFace: "Cambria", fontSize: 32, bold: true, color: C.accent1, valign: "middle", objectName: `Conclusion stat ${i + 1}` });
      text(s, t, { x: 4.2, y, w: 8.5, h: 0.8, fontSize: 18, color: C.background1, valign: "middle", objectName: `Conclusion text ${i + 1}` });
    });
    text(s, "Thank you", { x: 0.6, y: 5.6, w: 12.13, h: 0.7, fontFace: "Cambria", fontSize: 32, bold: true, color: C.background1, objectName: "Thanks" });
    note(s, "close");
  };

  SL.agenda = async () => {
    const s = slideFor("agenda", "CONTENT");
    title(s, "Outline");
    const items = [["Problem and idea", "why one score is not enough; SP-SVM folds evidence into a 2D map"],
      ["Data and audit", `${D.clean.toLocaleString("en-US")} clean ClinVar missense variants; predictors trained on ClinVar removed`],
      ["Protocol", "gene-disjoint folds, nested selection, paired tests over 15 folds"],
      ["Results", "the map, 17 baselines, six design choices, calibration and cost"],
      ["How far it holds", `disjoint subsamples, 30k and all ${D.clean.toLocaleString("en-US")} variants; decision thresholds`],
      ["Beyond the proposal", "no predictor scores; splitting the features into stages, by rules or by clustering"]];
    items.forEach(([h, b], i) => {
      const x = 0.6 + (i % 3) * 4.165, y = 1.5 + Math.floor(i / 3) * 2.45;
      card(s, x, y, 3.8, 2.15, C.background2, `Outline card ${i + 1}`);
      s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: y + 0.3, w: 0.62, h: 0.62, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `Outline circle ${i + 1}` });
      text(s, String(i + 1), { x: x + 0.3, y: y + 0.3, w: 0.62, h: 0.62, fontFace: "Cambria", fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle", objectName: `Outline number ${i + 1}` });
      text(s, h, { x: x + 1.1, y: y + 0.3, w: 2.5, h: 0.62, fontSize: 18, bold: true, color: C.text2, valign: "middle", objectName: `Outline head ${i + 1}` });
      text(s, b, { x: x + 0.3, y: y + 1.1, w: 3.25, h: 0.95, fontSize: 14, color: C.text1, valign: "top", objectName: `Outline body ${i + 1}` });
    });
    note(s, "agenda");
  };

  SL.allvar = async () => {
    const s = slideFor("allvar", "CONTENT");
    title(s, `All ${D.clean.toLocaleString("en-US")} variants: SP-SVM above the linear models, ranking best`);
    const fitTxt = (sec) => (sec >= 3600 ? `${hours(sec)} h` : sec >= 120 ? `${mins(sec)} min` : `${f1(sec)} s`);
    const rows = [["Logistic regression", "logistic_regression", false], ["Linear SVM", "linear_svm", false], ["RBF-SVM", "rbf_svm", false], ["SP-SVM, 2 stages (2D map)", "sp_main", true]];
    s.addTable([[hdr("Method"), hdr("Bal. acc. (%)", "right"), hdr("ROC-AUC", "right"), hdr("No weights (%)", "right"), hdr("Fit / fold", "right")],
      ...rows.map(([n, k, hi]) => [cell(n, hi), cell(f2(FK[`${k}_balanced`].ba), hi, "right"), cell(f4(FK[`${k}_balanced`].auc), hi, "right"), cell(f2(FK[k].ba), hi, "right"),
        cell(fitTxt(FK[`${k}_balanced`].fit), hi, "right")])],
      { x: 0.6, y: 1.5, w: 8.3, colW: [3.1, 1.4, 1.3, 1.4, 1.1], ...TBL, rowH: 0.5, objectName: "All-variant table" });
    text(s, "Balanced class weights unless stated; fit times from parallel runs (linear models on the laptop, kernel methods eight at a time on a Colab CPU runtime).",
      { x: 0.6, y: 4.2, w: 8.3, h: 0.6, fontSize: 12, color: C.accent4, valign: "top", objectName: "Table note" });
    const vsLR = FT["balanced:balanced_accuracy:sp_main_balanced:logistic_regression_balanced"], vsRBF = FT["balanced:balanced_accuracy:sp_main_balanced:rbf_svm_balanced"];
    const aucRBF = FT["balanced:roc_auc:sp_main_balanced:rbf_svm_balanced"];
    [[`${sg(vsLR.d)} pts`, `over logistic regression, better on ${vsLR.better} of 15 folds (Holm ${pp(vsLR.p)})`, C.accent1],
     [`${f4(FK.sp_main_balanced.auc)}`, `ROC-AUC, against ${f4(FK.rbf_svm_balanced.auc)} for the RBF-SVM (higher on ${aucRBF.better} of 15 folds); balanced accuracy level (${sg(vsRBF.d)}, n.s.)`, C.accent2],
     ["20×", "the training data of the subsample: about 160,000 variants per fold; the linear models do not gain from it", C.text2]].forEach(([b, t, col], i) => stat(s, b, t, 9.3, 1.45 + i * 1.65, 3.43, col, `All-variant ${i + 1}`, 26));
    src(s, `All ${D.clean.toLocaleString("en-US")} clean variants, natural class ratio (30% pathogenic) · 15 gene-disjoint folds · paired Wilcoxon tests, Holm-corrected`);
    note(s, "allvar");
  };

  SL.thresholds = async () => {
    const s = slideFor("thresholds", "CONTENT");
    title(s, "Without class weights, the RBF-SVM's lead is a threshold effect");
    const methods = [["Logistic regression", "logistic_regression"], ["Linear SVM", "linear_svm"], ["RBF-SVM", "rbf_svm"], ["SP-SVM (2D map)", "sp_main"]];
    const labels = methods.map(([n]) => n);
    const data = [["No weights, default threshold", "default"], ["No weights, prior rule", "prior"], ["No weights, best training threshold", "ba_max_train"]]
      .map(([name, rule]) => ({ name, labels, values: methods.map(([, k]) => TH[`${k}@${rule}`]) }));
    data.push({ name: "Balanced class weights", labels, values: methods.map(([, k]) => FK[`${k}_balanced`].ba) });
    s.addChart(pres.charts.BAR, data, {
      x: 0.6, y: 1.35, w: 7.9, h: 5.05, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
      chartColors: [THEME.colors.accent6, THEME.colors.accent2, THEME.colors.dk2, THEME.colors.accent1],
      valAxisMinVal: 93.5, valAxisMaxVal: 95.0, valAxisMajorUnit: 0.5, valAxisLabelFormatCode: "0.0",
      showValAxisTitle: true, valAxisTitle: "Balanced accuracy (%)", valAxisTitleFontSize: 12, valAxisTitleColor: "52514E", valAxisTitleFontFace: "+mn-lt",
      valAxisLabelFontSize: 12, valAxisLabelColor: "52514E", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, catAxisLabelColor: "1B1B1B", catAxisLabelFontFace: "+mn-lt",
      valGridLine: { color: "D5DCE4", size: 0.5 }, catGridLine: { style: "none" },
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 9, dataLabelColor: "1B1B1B", dataLabelFontFace: "+mn-lt",
      showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: "+mn-lt", legendColor: "1B1B1B",
      objectName: "Threshold chart", altText: "Balanced accuracy of four methods on all variants: no weights at the default threshold, with two training-chosen thresholds, and with balanced class weights" });
    const d0 = TT["rule_default:sp_main:rbf_svm"], d1 = TT["rule_prior:sp_main:rbf_svm"], d2 = TT["rule_ba_max_train:sp_main:rbf_svm"];
    const l1 = TT["rule_prior:sp_main:logistic_regression"], l2 = TT["rule_ba_max_train:sp_main:logistic_regression"], vb = TT["vs_balanced:sp_main:sp_main"];
    [[`${sg(d0.d)} to ${sg(d1.d)}`, `SP-SVM minus RBF-SVM at the default threshold (Holm ${pp(d0.p)}), then with the prior rule (n.s.); ${sg(d2.d)} with the best training threshold`, C.accent1],
     [`${sg(l1.d)} / ${sg(l2.d)}`, `points of SP-SVM over logistic regression with the two rules, ${Math.min(l1.better, l2.better)} of 15 folds`, C.accent2],
     [`${sg(vb.d)} pts`, `prior rule against balanced weights for SP-SVM (Holm ${pp(vb.p)}): weights change the fit, not only the threshold`, C.text2]].forEach(([b, t, col], i) => stat(s, b, t, 8.85, 1.45 + i * 1.65, 3.88, col, `Threshold ${i + 1}`, 24));
    src(s, "Thresholds chosen on out-of-fold training scores only: prior rule = Platt probability above the training share of pathogenic variants");
    note(s, "thresholds");
  };

  SL.grouping = async () => {
    const s = slideFor("grouping", "CONTENT");
    title(s, "Grouping rules: none beats the hand-made split, or a random one");
    const star = (r) => (r && r.p !== null && r.p < 0.05 ? "*" : "");
    const comp = (k, fixed) => fixed || (GM[k] && GM[k].comp ? GM[k].comp.replace(/ \| /g, " | ") : "random");
    const rows = [["Hand-made C | A+P (main)", "sp_main", "C9 | A12 P8", true], ["One stage, all 29", "sp_1stage", "C9 A12 P8", false],
      ["Random, 2 groups (5 draws)", "random_k2", "random", false], ["Correlation, 2 groups", "auto_values_k2", null, false],
      ["Missingness, 2 groups", "auto_missing_k2", null, false], ["Interaction, 2 groups", "auto_interaction_k2", null, false],
      ["Correlation, 3 groups", "auto_values_k3", null, false], ["Hand-made C | A | P", "sp_3stage", "C9 | A12 | P8", false]];
    s.addTable([[hdr("Partition"), hdr("Stages found (most frequent)"), hdr("Main 10k", "right"), hdr("Disjoint 10k", "right")],
      ...rows.map(([n, k, fixed, hi]) => [cell(n, hi), cell(comp(k, fixed), hi), cell(f2(GM[k].ba) + star(GM[k]), hi, "right"), cell(f2(GR[k].ba) + star(GR[k]), hi, "right")])],
      { x: 0.6, y: 1.45, w: 8.3, colW: [3.1, 2.8, 1.2, 1.2], ...TBL, fontSize: 12.5, rowH: 0.46, objectName: "Grouping table" });
    const minP = Math.min(...Object.values(G).map((g) => g.vs_random_min_p));
    const best = Math.max(...[GM, GR].flatMap((g) => Object.values(g).filter((r) => r.d !== null).map((r) => r.d)));
    const found = Math.max(...[GM, GR].flatMap((g) => Object.entries(g).filter(([k]) => k.startsWith("auto_")).map(([, r]) => r.share_main || 0)));
    [[`${Math.round(found * 15)} of 15`, "folds in which a rule finds C | A+P: correlation puts the predictors with conservation (A | C+P)", C.accent1],
     [`p ≥ ${minP.toFixed(3)}`, "no rule differs from random partitions of the same shape (Holm, both subsamples)", C.accent2],
     [`${sg(best)} pts`, "the best rule against C | A+P (n.s.): the grouping shapes the view, not the accuracy", C.text2]].forEach(([b, t, col], i) => stat(s, b, t, 9.3, 1.45 + i * 1.65, 3.43, col, `Grouping ${i + 1}`, 26));
    src(s, "29 features · balanced accuracy (%), 15 gene-disjoint folds per subsample · * Holm p < 0.05 against C | A+P · rules see the training fold only");
    note(s, "grouping");
  };

  SL.dc = async () => {
    const s = slideFor("dc", "CONTENT");
    title(s, "Dynamic clustering (DC-KNN) finds the families, not a better split");
    const im = await image(s, "final_dc_weights.png", 0.6, 1.75, 7.9, 4.3, "Adaptive weights of the three groups found by dynamic clustering, and the feature profiles in group order", "DC figure", "left");
    text(s, "(a) weight of every group on six blocks of its profile: correlations of values and of missingness with C, A and P · (b) the 29 profiles, features in group order",
      { x: 0.6, y: 1.75 + im.h + 0.12, w: 7.9, h: 0.55, fontSize: 11, color: C.text2, valign: "top", objectName: "DC figure note" });
    const cards = [[`${of15(DM.dc_k3_b4.share_3fam)} of 15`, `folds in which three groups (β = 4) are exactly C\u00a0|\u00a0A\u00a0|\u00a0P; the earlier rules: at most ${dcPrevMax()} of 15`, C.accent1],
      [`${of15(DM.dcc_main_n2_b4.share_AP)} of 15`, "folds in which the compact split inside C\u00a0|\u00a0A+P separates allele frequency from the predictors", C.accent2],
      [`${sg(dcBest())} pts`, "the best clustering rule against C\u00a0|\u00a0A+P (n.s.); none beats random partitions of the same shape", C.text2]];
    cards.forEach(([b, t, col], i) => stat(s, b, t, 8.9, 1.45 + i * 1.65, 3.83, col, `DC ${i + 1}`, 26));
    src(s, "Sabri et al. (2024), J. Classif. 41:264-288 · 29 features, main subsample, 15 gene-disjoint folds · figure: first training fold");
    note(s, "dc");
  };

  let last = null;
  for (const id of ORDER) {
    if (SECTION[id] !== last) { pres.addSection({ title: SECTION[id] }); last = SECTION[id]; }
    await SL[id]();
  }
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  const md = ["# SP-SVM final presentation: slide titles and speaker notes", "", "Built by docs/final_deck/build_final_deck.js from docs/final_deck/numbers.json. File: docs/SPSVM_final_presentation.pptx.", ""];
  log.forEach((e, i) => md.push(`## Slide ${i + 1}: ${e.title}`, "", e.notes, ""));
  fs.writeFileSync(path.join(ROOT, "docs", "final_presentation_notes.md"), md.join("\n"));
  console.log("wrote", OUT, log.length, "slides");
}

build().catch((e) => { console.error(e); process.exit(1); });
