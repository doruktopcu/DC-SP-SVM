// Builds two decks from one set of slide definitions:
//   docs/SPSVM_mid_report_6slides.pptx   (5-minute talk, cover included)
//   docs/SPSVM_mid_report_16slides.pptx  (extended version, cover included)
// and the matching speaker notes: docs/mid_report_slides_6.md, docs/mid_report_slides_16.md.
// Run: NODE_PATH=<pptxgenjs dir>:<dir with react-icons, react, react-dom, sharp> node docs/mid_report_deck/build_decks.js <path to pptx skill>
// Numbers come from results/*.csv (see REPORT.md); they are typed here from those files, not computed.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const { FaBalanceScale, FaEyeSlash, FaSyncAlt, FaDna, FaCogs, FaChartLine, FaCheckCircle, FaExclamationTriangle } = require("react-icons/fa");

const SKILL = process.argv[2];
const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
const ROOT = path.resolve(__dirname, "..", "..");
const FIG = (f) => path.join(ROOT, "figures", f);
const ASSET = (f) => path.join(__dirname, "assets", f);

const THEME = {
  name: "SP-SVM Mid-term",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1B1B", lt1: "FCFCFB", dk2: "14213D", lt2: "EEF2F7",
    accent1: "EB6834", accent2: "2A78D6", accent3: "1BAF7A", accent4: "52514E",
    accent5: "FBE3D8", accent6: "C9D6EA", hlink: "2A78D6", folHlink: "6250D6",
  },
};
const FOOTER = "CMP730 Pattern Classification · Doruk Topcu · SP-SVM mid-term progress";

// ---------------------------------------------------------------- speaker notes
const N6 = {
  cover: "Hello, I'm Doruk. My project asks one question: can we classify disease-causing genetic variants with a model whose decision you can actually look at, a two-dimensional map, without giving up accuracy? In five minutes I'll cover why, the method, and what the first results show.",
  why: "A missense variant changes one amino acid in a protein. Is that change harmless or disease-causing? ClinVar is the main public database, and about 2.4 million of its variants are of uncertain significance. That is more than all the pathogenic and benign variants together. Computational predictors are one tool for closing that gap.\n\nWhy build another one, when REVEL or AlphaMissense already report very high accuracy? Three reasons. Guidelines count a computed score only as supporting evidence. Most strong tools are black boxes, and ensembles reuse each other's evidence. And many were trained on ClinVar or HGMD labels, so testing them on ClinVar overstates their accuracy. In my data, 6 of the 18 protein predictors were trained that way. So the goal is not a higher score. It is a decision you can inspect, at almost no cost in accuracy.",
  data: "The data is my own ClinVar export, germline missense variants with at least one review star, annotated with OpenCRAVAT. That gives about 210 thousand variants, 62 thousand pathogenic and 147 thousand benign, across 15 thousand genes.\n\nI built three evidence groups: conservation across species, how common the variant is in the population, and eight protein-level predictors that passed my circularity audit.\n\nOne surprise: allele frequency is missing for 59 percent of pathogenic variants but only 6 percent of benign ones. A variant never seen in healthy people is suspicious, so I keep missing as information. Experiments use a balanced subsample of ten thousand variants, always split by gene, so test genes are never seen in training.",
  method: "Instead of putting all features into one model, I go one evidence group at a time. Stage one trains an SVM on conservation only. Each variant becomes a point on a 2D map: the SVM score, and a second direction that keeps what the score misses. Stage two takes that point plus the allele-frequency features, trains a new SVM, and outputs a new 2D point. Stage three does the same with the protein predictors. A final classifier draws the boundary on the last map, shown on the right for genes the model never saw.\n\nTwo details keep this honest. The scores passed between stages are out-of-fold, so no stage learns from over-confident training scores. And every split is by gene.",
  results: "Every method here uses the same fifteen gene-disjoint folds. The full RBF SVM on all 29 features reaches 94.5 percent balanced accuracy. SP-SVM with the three stages of my proposal and only a two-dimensional map reaches 94.1. That equals logistic regression and the linear SVM, and it beats PCA by 2.7 points and PLS by one, both significant after correction.\n\nThe weak point was ranking: ROC-AUC of 0.96 against 0.98 for the full models. A logistic regression as the final classifier lifts it to 0.984, confirmed by nested cross-validation in all fifteen folds. The second finding is the number of stages. Splitting the same features into two stages, conservation first and then allele frequency and protein predictors together, reaches 94.5 percent and a ROC-AUC of 0.986. The inner loop chose that split in fourteen of fifteen folds. So a two-dimensional map equals the full RBF SVM in accuracy and beats it in ranking, and this held on fresh data and on three times more variants.",
  next: "I also tried other design changes: linear stages, no cross-fitting, a residual or orthogonal second coordinate, three or four map dimensions, other group orders and tuning. None improved on the baseline. Further checks: probabilities are well calibrated, removing the missing-value indicators costs about 1.4 points, and random splits score only 0.1 to 0.2 points higher than gene-disjoint ones. A second tabular dataset, breast-cancer measurements, shows the same pattern, and the logistic final classifier fixes the ranking there too.\n\nSince then I cleaned the data to 199 thousand missense variants and repeated everything: the two-stage map reaches 94.6 percent, 0.2 points above the full RBF SVM. Amino-acid substitution features and tuning the kernel width add nothing, and the protein predictors carry most of the signal. I dropped the map of uncertain variants, because they have no ground truth. Next: the final figures, the final report and presentation. Thank you.",
};

const N16 = {
  cover: N6.cover.replace("In five minutes I'll", "I'll"),
  problem: "When a patient's genome is sequenced we find thousands of variants. Most are harmless, a few cause disease, and the clinician needs to know which. Missense variants are among the hardest cases: they change one amino acid, so the protein is still made, just slightly different.\n\nClinVar is the main public database. About 2.4 million germline variants in it are of uncertain significance, more than the pathogenic, likely pathogenic, benign and likely benign variants put together. Each of those is a result that cannot be acted on.",
  why: "Why build another classifier? First, guidelines count a computational score only as supporting evidence, the weakest level. One reason is that you cannot see why a tool said what it said. Second, most strong predictors are black boxes, and ensemble tools are built on other tools, so the same evidence is counted more than once. Third, circularity: many tools were trained on ClinVar or HGMD labels, so testing them on ClinVar partly tests them on their own training data. Grimm and colleagues showed this in 2015. So my goal is not to beat their accuracy. It is a decision you can read, and an honest measurement of what that costs.",
  data: "The data is my own ClinVar export: germline missense variants with at least one review star and no conflicting classifications, annotated with OpenCRAVAT using 184 annotators. About 210 thousand variants, 62 thousand pathogenic and 147 thousand benign, across 15 thousand genes.\n\nThree evidence groups: conservation, allele frequency, and eight audited protein predictors. Allele frequency is missing for 59 percent of pathogenic variants but only 6 percent of benign ones, so I keep missing as information. Experiments use a balanced subsample of ten thousand variants.",
  audit: "Before using any predictor I checked its paper for the labels it was trained on. Six were trained on ClinVar or HGMD labels: REVEL, VEST, BayesDel, ClinPred, MetaRNN and VARITY. They are removed. Four more are held out as a conservative choice: MetaSVM and MetaLR, PolyPhen-2 and CADD, because their training data overlaps ClinVar indirectly. Eight are kept.\n\nTwo caveats. For several kept tools I read only the abstract. And even the kept tools are not fully independent of the labels, because ClinVar submitters use some of them as evidence. No feature filter removes that.",
  protocol: "The protocol is strict. Splits are gene-disjoint: gene is the group, so test genes never appear in training. Five folds, three repeats, fifteen folds in total. Everything is fit inside the training fold, including scaling, imputation and every model, and the cross-fitted stage scores are out-of-fold. Metrics are balanced accuracy, ROC-AUC, MCC and macro-F1. Comparisons use paired Wilcoxon tests across the fifteen folds with Holm correction.",
  method: N6.method,
  stageprog: "This is why the stagewise design makes sense. Conservation alone gives about 83 percent balanced accuracy. Adding allele frequency lifts it to about 90, and adding the protein predictors to about 94. At every stage the two-dimensional map is within half a point of an RBF SVM given the same groups: 82.6 against 82.5, 89.8 against 90.0, and 94.1 against 94.5.",
  map: "This is the map itself, for one test fold of 1,963 variants from genes the model never saw. After stage one, conservation separates the classes only partly. After stage two, the benign cluster moves left and spreads. After stage three, the two classes sit on opposite ends of one diagonal, and the black line is the final decision boundary. The second coordinate is 92 percent correlated with the first, which means the map is closer to one dimension bent into a curve than a full plane.",
  results: "Here are all methods on the same folds. The full RBF SVM reaches 94.5. SP-SVM with a two-dimensional map and three stages reaches 94.1 with an RBF final classifier, and 94.1 with a logistic-regression final chosen by nested cross-validation. With two stages instead of three it reaches 94.5, the same as the full RBF SVM. Against other ways of getting to two or three dimensions it does better: 2.7 points above PCA, one point above PLS, all significant after correction. A one-shot 2D SVM projection ties with the three-stage design on accuracy. The difference is that SP-SVM shows the evidence stage by stage.",
  ranking: "The weak point was ranking: ROC-AUC of 0.959, below the full models at 0.983 to 0.985. I suspected the final RBF SVM on the map. Replacing it with a logistic regression raises ROC-AUC to 0.984, a gain of 0.025 that survives correction, with no change in accuracy. Tuning the RBF's C by inner cross-validation gives only 0.004. So the gap came from the final classifier, not from the map.",
  nested: "I chose logistic regression after seeing the test folds, so I confirmed it with nested cross-validation. Inside each training fold, an inner loop scored logistic regression against the RBF SVM by ROC-AUC. It picked logistic regression in all fifteen folds, so the nested result is identical to the fixed logistic result: AUC 0.9836. Balanced accuracy is 94.07, 0.06 points below the RBF final, which is not significant. The limit: only two final classifiers were compared, and the stage settings are still at defaults.",
  ablations: "I tested design changes against the baseline map. Linear stages whose second axis repeats the score collapse the map: correlation 1.00, accuracy down 0.28 points. That was partly my implementation, so I repeated it with an orthogonal second axis: still 0.2 to 0.3 points worse than RBF stages. An orthogonal axis on RBF stages lowers the correlation to 0.86 but costs 0.3 to 0.4 points. A residual second coordinate costs 0.2 points, and turning off cross-fitting costs a little. Other group orders stay within 0.15 points, and a third or fourth coordinate adds nothing. So with three stages nothing helps; the one thing that does is fewer stages.",
  stages: "A late finding. The same 29 features can be split into any number of stages. One stage, a single two-dimensional map of everything, reaches 94.4. Two stages, conservation first and then allele frequency with protein predictors, reach 94.5. Three stages, my original design, reach 94.1, and six stages 93.8. Fewer stages are better, plausibly because each stage compresses its input to two numbers and loses information. I noticed this after seeing the folds, so I confirmed it with nested cross-validation among five partitions: it was chosen in fourteen of fifteen folds, and the nested result is 94.50, equal to the full RBF SVM and 0.43 points above three stages. It held on three fresh ten-thousand-variant draws and on thirty thousand variants: equal to the full RBF SVM each time, and 0.3 to 0.6 points above three stages. Caveat: the five candidates were mine, and all the data come from one ClinVar export.",
  clean: "I then fixed one cleaning standard: from 209,792 export rows I removed rows without annotation, repeated rows, risk-allele-only labels, zero-star rows, and everything that is not missense on the primary transcript. 199,011 variants remain, 60 thousand pathogenic and 139 thousand benign. I repeated all methods on a balanced 10k subsample. The baselines are all within 0.2 points; the two-stage SP-SVM is best at 94.62, 0.21 above the RBF SVM, with a Holm p of 0.024. Nineteen amino-acid substitution features, BLOSUM62, Grantham distance and others, add nothing, because the protein predictors already encode them. Tuning the stage kernel width gives 94.54 to 94.61, flat. In a one-fold look at four stages the AUC of the stage score rises from 0.89 with conservation to 0.95, 0.98 and 0.98, and the protein predictors carry most of the signal. Variants of uncertain significance are not used: they have no ground truth.",
  checks: "Several further checks. Probabilities of the logistic final classifier are well calibrated, with an expected calibration error of 0.015. Random splits score only 0.06 to 0.21 points higher than gene-disjoint ones, so gene leakage is small here. Without the missing-value indicators every method loses 1.2 to 1.4 points: the model relies on the fact that a value is absent from population databases. SVM-RFE, which removes features, gives 89.6 percent with two features, far below a two-dimensional map that combines them. Nested tuning of C and gamma changes nothing, and so does tuning the stage gamma. With 30,000 variants every method gains 0.1 to 0.3 points and the gaps stay. On the breast-cancer dataset the pattern holds: SP-SVM is within 0.3 points, its ranking is weaker with the RBF final and fixed by the logistic final, to 0.994.",
  limits: "What the results show: with two stages a two-dimensional map matches the full-feature RBF SVM, its ranking matches the linear models with a logistic final, and both choices hold under nested cross-validation. What they do not show yet: the results are on one ten-thousand-variant subsample, though 30,000 variants and all-variant runs for linear models agree; the five partitions were chosen by me; no DNA or protein sequence is used; 4.4 percent of the subsample are not missense on the main transcript, which a sensitivity analysis shows does not change the conclusions; and the uncertain variants have no ground truth, so that map was dropped. Since this talk's first version I also cleaned the data (199 thousand missense variants), added substitution features and tuned the stage gamma: neither helped.",
  next: "Done since: a cleaning standard (199,011 variants), amino-acid substitution features, stage gamma tuning, and a first stage-by-stage analysis. Left: the final figures, the final presentation on 17 or 24 December and the final report in the course template. Thank you.",
};

// ---------------------------------------------------------------- helpers
async function iconPng(Icon, color = "#FFFFFF") {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Icon, { color, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

const SECTION = {
  cover: "Opening", why6: "Motivation", problem: "Motivation", why: "Motivation",
  data: "Data and method", audit: "Data and method", protocol: "Data and method", method: "Data and method",
  map: "Results", results: "Results", ranking: "Results", nested: "Results", stages: "Results",
  ablations: "Results", checks: "Results", clean: "Results", limits: "Next steps", next: "Next steps",
};
const ORDER6 = ["cover", "why6", "data", "method", "results", "next"];
const ORDER16 = ["cover", "problem", "why", "data", "audit", "protocol", "method", "map", "results", "ranking", "nested", "stages", "ablations", "checks", "clean", "limits", "next"];

async function buildDeck(kind) {
  const six = kind === "6";
  const order = six ? ORDER6 : ORDER16;
  const NOTES = six ? N6 : N16;
  const OUT = path.join(ROOT, "docs", `SPSVM_mid_report_${kind}slides.pptx`);
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.title = "Sequential Projection SVM for Genetic Variant Classification";
  pres.author = "Doruk Topcu";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;
  const log = [];

  const footer = (color) => [{ text: { text: FOOTER, options: { x: 0.6, y: 6.98, w: 9.5, h: 0.3, fontSize: 10, color, margin: 0 } } }];
  const titlePh = (color) => ({ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.13, h: 0.95, fontSize: 30, bold: true, color, align: "left", valign: "top", margin: 0 }, text: "" } });
  pres.defineSlideMaster({ title: "COVER", background: { color: C.text2 }, objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.7, w: 7.9, h: 2.3, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 0.6, y: 4.25, w: 7.9, h: 0.5, fontSize: 20, color: C.accent6, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "byline", type: "body", x: 0.6, y: 4.85, w: 7.9, h: 0.45, fontSize: 16, color: C.background2, margin: 0 }, text: "" } },
  ] });
  pres.defineSlideMaster({ title: "CONTENT", background: { color: C.background1 }, objects: [titlePh(C.text2), ...footer(C.accent4)],
    slideNumber: { x: 12.23, y: 6.98, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right", margin: 0 } });
  pres.defineSlideMaster({ title: "CLOSING", background: { color: C.text2 }, objects: [titlePh(C.background1), ...footer(C.accent6)],
    slideNumber: { x: 12.23, y: 6.98, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6, align: "right", margin: 0 } });

  const card = (slide, x, y, w, h, fill, name) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name });
  const text = (slide, t, opts) => slide.addText(t, { isTextBox: true, margin: 0, ...opts });
  const hdr = (t, align = "left") => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align } });
  const cell = (t, hi, align = "left") => ({ text: t, options: { bold: hi, fill: { color: hi ? THEME.colors.accent5 : THEME.colors.lt1 }, align } });
  const TBL = { fontSize: 14, fontFace: "Calibri", color: C.text1, border: { type: "solid", pt: 0.5, color: "D5DCE4" }, valign: "middle" };
  const slideFor = (id, master) => pres.addSlide({ masterName: master, sectionTitle: SECTION[id] });
  const title = (s, t) => { s.addText(t, { placeholder: "title" }); log.push({ title: t }); };
  const note = (s, id) => { s.addNotes(NOTES[id]); log[log.length - 1].notes = NOTES[id]; };

  const SL = {};

  SL.cover = async () => {
    const s = slideFor("cover", "COVER");
    title(s, "Sequential Projection SVM for Genetic Variant Classification");
    s.addText("CMP730 Pattern Classification · Mid-term progress" + (six ? "" : " (extended)"), { placeholder: "subtitle" });
    s.addText("Doruk Topcu · Hacettepe University · November 2026", { placeholder: "byline" });
    card(s, 8.95, 1.55, 3.85, 3.55, C.background1, "Map card");
    s.addImage({ path: ASSET("final_map_panel.png"), x: 9.07, y: 1.67, w: 3.61, h: 2.94, altText: "SP-SVM final 2D map of held-out variants: benign (blue) left, pathogenic (orange) right, with the decision boundary", objectName: "Final map" });
    text(s, "Held-out variants on the learned 2D map", { x: 9.07, y: 4.66, w: 3.61, h: 0.3, fontSize: 11, color: C.accent4, align: "center", objectName: "Map caption" });
    note(s, "cover");
  };

  SL.problem = async () => {
    const s = slideFor("problem", "CONTENT");
    title(s, "Most ClinVar variants still have no clinical answer");
    text(s, "A missense variant changes a single amino acid. Is that change disease-causing or harmless?", { x: 0.6, y: 1.4, w: 12.13, h: 0.45, fontSize: 18, color: C.text1, objectName: "Question" });
    [["2.42 M", "variants of uncertain significance (VUS)", true], ["0.45 M", "pathogenic or likely pathogenic", false], ["1.51 M", "benign or likely benign", false]].forEach(([num, label, hi], i) => {
      const x = 0.6 + i * 4.165;
      card(s, x, 2.2, 3.8, 2.75, hi ? C.text2 : C.background2, `Stat card ${i + 1}`);
      text(s, num, { x: x + 0.35, y: 2.55, w: 3.1, h: 1.2, fontFace: "Cambria", fontSize: 60, bold: true, color: hi ? C.accent1 : C.text2, objectName: `Stat ${i + 1}` });
      text(s, label, { x: x + 0.35, y: 3.85, w: 3.1, h: 0.8, fontSize: 16, color: hi ? C.background1 : C.text1, valign: "top", objectName: `Stat label ${i + 1}` });
    });
    text(s, "Uncertain variants outnumber all definitive classifications combined.", { x: 0.6, y: 5.35, w: 12.13, h: 0.5, fontSize: 22, bold: true, color: C.text2, objectName: "Takeaway" });
    text(s, "Source: ClinVar germline variants, web search filter panel, October 2026 (all variant types).", { x: 0.6, y: 6.45, w: 12.13, h: 0.3, fontSize: 10, color: C.accent4, objectName: "Source" });
    note(s, "problem");
  };

  const reasons = [
    [FaBalanceScale, C.accent1, "Weak evidence", "Guidelines count computational scores only as supporting evidence (ACMG/AMP PP3/BP4)."],
    [FaEyeSlash, C.accent2, "A black box", "One number, no view of which evidence drove it. Ensembles reuse other tools and count evidence twice."],
    [FaSyncAlt, C.accent3, "Circularity", "Many tools trained on ClinVar or HGMD labels, which inflates ClinVar tests. 6 of the 18 predictors in our data were."],
  ];
  SL.why6 = async () => {
    const s = slideFor("why6", "CONTENT");
    title(s, "Most variants have no answer, and a score is not enough");
    [["2.42 M", "variants of uncertain significance", true], ["0.45 M", "pathogenic or likely pathogenic", false], ["1.51 M", "benign or likely benign", false]].forEach(([num, label, hi], i) => {
      const x = 0.6 + i * 4.165;
      card(s, x, 1.4, 3.8, 1.4, hi ? C.text2 : C.background2, `Stat card ${i + 1}`);
      text(s, num, { x: x + 0.3, y: 1.5, w: 1.95, h: 1.2, fontFace: "Cambria", fontSize: 32, bold: true, color: hi ? C.accent1 : C.text2, valign: "middle", objectName: `Stat ${i + 1}` });
      text(s, label, { x: x + 2.2, y: 1.5, w: 1.5, h: 1.2, fontSize: 14, color: hi ? C.background1 : C.text1, valign: "middle", objectName: `Stat label ${i + 1}` });
    });
    text(s, "Why another classifier?", { x: 0.6, y: 3.0, w: 12.13, h: 0.4, fontSize: 20, bold: true, color: C.text2, objectName: "Why heading" });
    for (let i = 0; i < 3; i++) {
      const [Icon, col, head, body] = reasons[i];
      const x = 0.6 + i * 4.165;
      card(s, x, 3.5, 3.8, 2.2, C.background2, `Reason card ${i + 1}`);
      s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 3.7, w: 0.6, h: 0.6, fill: { color: col }, line: { color: col }, objectName: `Icon circle ${i + 1}` });
      s.addImage({ data: await iconPng(Icon), x: x + 0.39, y: 3.84, w: 0.32, h: 0.32, altText: head, objectName: `Icon ${i + 1}` });
      text(s, head, { x: x + 1.0, y: 3.7, w: 2.6, h: 0.6, fontSize: 18, bold: true, color: C.text2, valign: "middle", objectName: `Reason head ${i + 1}` });
      text(s, body, { x: x + 0.25, y: 4.45, w: 3.3, h: 1.15, fontSize: 14, color: C.text1, valign: "top", objectName: `Reason body ${i + 1}` });
    }
    card(s, 0.6, 5.85, 12.13, 0.6, C.text2, "Goal band");
    text(s, [{ text: "Goal: ", options: { bold: true, color: C.accent1 } }, { text: "not a higher score, but a decision you can inspect, at almost no cost in accuracy.", options: { bold: true, color: C.background1 } }],
      { x: 0.9, y: 5.85, w: 11.6, h: 0.6, fontSize: 18, valign: "middle", objectName: "Goal" });
    text(s, "Source: ClinVar, Oct 2026 · Richards et al., Genet Med 2015 · Grimm et al., Hum Mutat 2015 · own audit of 18 predictors", { x: 0.6, y: 6.58, w: 12.13, h: 0.3, fontSize: 10, color: C.accent4, objectName: "Source" });
    note(s, "why");
  };

  SL.why = async () => {
    const s = slideFor("why", "CONTENT");
    title(s, "Existing predictors score well, but a score is not enough");
    const long = [
      [FaBalanceScale, C.accent1, "Treated as weak evidence", "Clinical guidelines count computational predictions only as supporting evidence (ACMG/AMP criteria PP3/BP4)."],
      [FaEyeSlash, C.accent2, "A black box", "One number per variant, with no view of which evidence drove it. Ensembles reuse other tools, so evidence is counted twice."],
      [FaSyncAlt, C.accent3, "Inflated by circularity", "Many tools were trained on ClinVar or HGMD labels, so testing them on ClinVar overstates accuracy. 6 of the 18 predictors in our data were."],
    ];
    for (let i = 0; i < 3; i++) {
      const [Icon, col, head, body] = long[i];
      const x = 0.6 + i * 4.165;
      card(s, x, 1.5, 3.8, 3.55, C.background2, `Reason card ${i + 1}`);
      s.addShape(pres.shapes.OVAL, { x: x + 0.35, y: 1.8, w: 0.8, h: 0.8, fill: { color: col }, line: { color: col }, objectName: `Icon circle ${i + 1}` });
      s.addImage({ data: await iconPng(Icon), x: x + 0.53, y: 1.98, w: 0.44, h: 0.44, altText: head, objectName: `Icon ${i + 1}` });
      text(s, head, { x: x + 0.35, y: 2.8, w: 3.1, h: 0.45, fontSize: 20, bold: true, color: C.text2, objectName: `Reason head ${i + 1}` });
      text(s, body, { x: x + 0.35, y: 3.3, w: 3.1, h: 1.6, fontSize: 15, color: C.text1, valign: "top", objectName: `Reason body ${i + 1}` });
    }
    card(s, 0.6, 5.35, 12.13, 0.85, C.text2, "Goal band");
    text(s, [{ text: "Goal: ", options: { bold: true, color: C.accent1 } }, { text: "not a higher score, but a decision you can inspect, at almost no cost in accuracy.", options: { bold: true, color: C.background1 } }],
      { x: 0.95, y: 5.35, w: 11.5, h: 0.85, fontSize: 20, valign: "middle", objectName: "Goal" });
    text(s, "Richards et al., Genet Med 2015 (ACMG/AMP guidelines) · Grimm et al., Hum Mutat 2015 (circularity) · own audit of 18 predictors", { x: 0.6, y: 6.45, w: 12.13, h: 0.3, fontSize: 10, color: C.accent4, objectName: "References" });
    note(s, "why");
  };

  SL.data = async () => {
    const s = slideFor("data", "CONTENT");
    title(s, "209,640 ClinVar missense variants, annotated with 184 tools");
    [["62,320", "pathogenic / likely pathogenic", C.accent1], ["147,301", "benign / likely benign", C.accent2], ["15,203", "genes", C.text2]].forEach(([num, label, col], i) => {
      const y = 1.5 + i * 1.3;
      text(s, num, { x: 0.6, y, w: 3.4, h: 0.75, fontFace: "Cambria", fontSize: 40, bold: true, color: col, objectName: `Data stat ${i + 1}` });
      text(s, label, { x: 0.6, y: y + 0.72, w: 3.4, h: 0.35, fontSize: 15, color: C.text1, objectName: `Data stat label ${i + 1}` });
    });
    text(s, "Three evidence groups", { x: 4.6, y: 1.5, w: 8.13, h: 0.4, fontSize: 18, bold: true, color: C.text2, objectName: "Groups heading" });
    s.addTable([[hdr("Group"), hdr("Features"), hdr("What it measures")],
      ["Conservation", "9", "how strongly the position is preserved across species"],
      ["Allele frequency", "12", "how common the variant is in healthy populations"],
      ["Protein predictors", "8", "only tools that passed the circularity audit"]],
      { x: 4.6, y: 1.95, w: 8.13, colW: [2.2, 1.1, 4.83], ...TBL, color: C.text1, rowH: 0.4, objectName: "Groups table" });
    card(s, 4.6, 3.85, 8.13, 1.5, C.background2, "Missingness callout");
    text(s, "59%", { x: 4.9, y: 4.0, w: 1.35, h: 0.75, fontFace: "Cambria", fontSize: 36, bold: true, color: C.accent1, objectName: "Missing P" });
    text(s, "pathogenic", { x: 4.9, y: 4.75, w: 1.35, h: 0.35, fontSize: 14, color: C.text1, objectName: "Missing P label" });
    text(s, "6%", { x: 6.35, y: 4.0, w: 1.2, h: 0.75, fontFace: "Cambria", fontSize: 36, bold: true, color: C.accent2, objectName: "Missing B" });
    text(s, "benign", { x: 6.35, y: 4.75, w: 1.2, h: 0.35, fontSize: 14, color: C.text1, objectName: "Missing B label" });
    text(s, "have no allele-frequency data at all. A variant never seen in healthy people is suspicious, so “missing” is kept as information.", { x: 7.75, y: 3.95, w: 4.75, h: 1.3, fontSize: 15, color: C.text1, valign: "middle", objectName: "Missing text" });
    text(s, [{ text: "Experiments: ", options: { bold: true, color: C.text2 } }, { text: "a balanced subsample of 10,000 variants (5,000 per class, 3,975 genes), always split by gene.", options: { color: C.text1 } }],
      { x: 0.6, y: 5.75, w: 12.13, h: 0.45, fontSize: 16, objectName: "Experiments line" });
    note(s, "data");
  };

  SL.audit = async () => {
    const s = slideFor("audit", "CONTENT");
    title(s, "6 of 18 protein predictors used ClinVar or HGMD labels");
    const cols = [
      ["6", "removed", C.accent1, "Trained on ClinVar or HGMD labels.", "REVEL, VEST, BayesDel, ClinPred, MetaRNN, VARITY"],
      ["4", "held out", C.accent4, "Conservative choice: UniProt disease labels overlap ClinVar, or built from other tools.", "MetaSVM, MetaLR, PolyPhen-2, CADD"],
      ["8", "kept", C.accent3, "No disease-label training found. These form the protein group.", "SIFT, PROVEAN, MutationAssessor, LRT, EVE, ESM1b, PrimateAI, AlphaMissense"],
    ];
    cols.forEach(([num, lab, col, why, names], i) => {
      const x = 0.6 + i * 4.165;
      card(s, x, 1.5, 3.8, 4.1, C.background2, `Audit card ${i + 1}`);
      text(s, num, { x: x + 0.35, y: 1.65, w: 1.1, h: 0.9, fontFace: "Cambria", fontSize: 48, bold: true, color: col, objectName: `Audit number ${i + 1}` });
      text(s, lab, { x: x + 1.45, y: 1.65, w: 2.1, h: 0.9, fontSize: 22, bold: true, color: C.text2, valign: "middle", objectName: `Audit label ${i + 1}` });
      text(s, why, { x: x + 0.35, y: 2.7, w: 3.1, h: 1.2, fontSize: 14, color: C.text1, valign: "top", objectName: `Audit reason ${i + 1}` });
      text(s, names, { x: x + 0.35, y: 3.95, w: 3.1, h: 1.5, fontSize: 15, bold: true, color: C.text2, valign: "top", objectName: `Audit names ${i + 1}` });
    });
    text(s, "Caveat: even the kept tools are not fully independent of ClinVar, because submitters use some of them as evidence. For several, only the abstract was read.", { x: 0.6, y: 5.85, w: 12.13, h: 0.6, fontSize: 15, color: C.text1, objectName: "Audit caveat" });
    text(s, "Source: results/feature_audit.md (17 papers checked by abstract; 10 by methods section)", { x: 0.6, y: 6.55, w: 12.13, h: 0.3, fontSize: 10, color: C.accent4, objectName: "Source" });
    note(s, "audit");
  };

  SL.protocol = async () => {
    const s = slideFor("protocol", "CONTENT");
    title(s, "Every comparison: same gene-disjoint folds, paired tests");
    const items = [
      [FaDna, C.accent1, "Gene-disjoint splits", "Gene is the group (StratifiedGroupKFold), so test genes never appear in training. 5 folds × 3 repeats = 15 folds."],
      [FaCogs, C.accent2, "Fit inside the training fold", "Scaling, imputation and every model use training data only. Cross-fitted stage scores are out-of-fold."],
      [FaChartLine, C.accent3, "Four metrics", "Balanced accuracy, ROC-AUC, MCC and macro-F1, reported as mean ± sd over the 15 folds."],
      [FaBalanceScale, C.text2, "Paired tests", "Wilcoxon signed-rank test across folds, with Holm correction for multiple comparisons."],
    ];
    for (let i = 0; i < 4; i++) {
      const [Icon, col, head, body] = items[i];
      const x = 0.6 + (i % 2) * 6.18, y = 1.5 + Math.floor(i / 2) * 2.35;
      card(s, x, y, 5.95, 2.15, C.background2, `Protocol card ${i + 1}`);
      s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: y + 0.3, w: 0.7, h: 0.7, fill: { color: col }, line: { color: col }, objectName: `Icon circle ${i + 1}` });
      s.addImage({ data: await iconPng(Icon), x: x + 0.47, y: y + 0.47, w: 0.36, h: 0.36, altText: head, objectName: `Icon ${i + 1}` });
      text(s, head, { x: x + 1.2, y: y + 0.3, w: 4.4, h: 0.7, fontSize: 20, bold: true, color: C.text2, valign: "middle", objectName: `Protocol head ${i + 1}` });
      text(s, body, { x: x + 0.3, y: y + 1.15, w: 5.35, h: 0.9, fontSize: 15, color: C.text1, valign: "top", objectName: `Protocol body ${i + 1}` });
    }
    text(s, "Subsample: 10,000 variants, 5,000 per class, 3,975 genes. Tuning of any choice uses the training folds only.", { x: 0.6, y: 6.3, w: 12.13, h: 0.4, fontSize: 15, color: C.text1, objectName: "Protocol note" });
    note(s, "protocol");
  };

  SL.method = async () => {
    const s = slideFor("method", "CONTENT");
    title(s, "SP-SVM builds a 2D map one evidence group at a time");
    s.addImage({ path: FIG("method_diagram.png"), x: 0.6, y: 1.45, w: 8.0, h: 2.875, altText: "SP-SVM pipeline: three stages, one per evidence group, each passing a 2D point to the next; a final classifier works on the last 2D point", objectName: "Method diagram" });
    s.addImage({ path: ASSET("final_map_panel.png"), x: 9.07, y: 1.4, w: 3.66, h: 2.98, altText: "Final SP-SVM map of held-out variants with the decision boundary", objectName: "Final map" });
    [["Benign", C.accent2, 9.3], ["Pathogenic", C.accent1, 10.75]].forEach(([lab, col, x]) => {
      s.addShape(pres.shapes.OVAL, { x, y: 4.52, w: 0.16, h: 0.16, fill: { color: col }, line: { color: col }, objectName: `Legend dot ${lab}` });
      text(s, lab, { x: x + 0.24, y: 4.45, w: 1.2, h: 0.3, fontSize: 12, color: C.text1, objectName: `Legend ${lab}` });
    });
    text(s, "Final map, held-out genes (n = 1,963)", { x: 9.07, y: 4.8, w: 3.66, h: 0.3, fontSize: 11, color: C.accent4, align: "center", objectName: "Map caption" });
    ["Each stage trains an SVM on the previous 2D point plus the next evidence group, and outputs a new 2D point.",
     "A final classifier draws the decision boundary on the last map (right: genes never seen in training).",
     "Scores passed between stages are out-of-fold, and every split is by gene."].forEach((t, i) => {
      const x = 0.6 + i * 4.165;
      s.addShape(pres.shapes.OVAL, { x, y: 5.3, w: 0.5, h: 0.5, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: `Step circle ${i + 1}` });
      text(s, String(i + 1), { x, y: 5.3, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", objectName: `Step number ${i + 1}` });
      text(s, t, { x: x + 0.65, y: 5.25, w: 3.15, h: 1.2, fontSize: 15, color: C.text1, valign: "top", objectName: `Step text ${i + 1}` });
    });
    note(s, "method");
  };

  SL.map = async () => {
    const s = slideFor("map", "CONTENT");
    title(s, "On held-out genes the classes separate along one diagonal");
    s.addImage({ path: FIG("spsvm_prelim3_map.png"), x: 0.6, y: 1.4, w: 12.13, h: 3.504, altText: "SP-SVM maps of held-out variants after stage 1, stage 2 and stage 3, with the final decision boundary", objectName: "Stage maps" });
    [["1,963", "held-out variants in this fold, all from genes unseen in training", C.text2],
     ["0.92", "correlation between the two map coordinates: the map is close to one bent line", C.accent1],
     ["Black line", "the final classifier's decision boundary on the last map", C.accent2]].forEach(([n, l, col], i) => {
      const x = 0.6 + i * 4.165;
      text(s, n, { x, y: 5.15, w: 3.8, h: 0.6, fontFace: "Cambria", fontSize: 28, bold: true, color: col, objectName: `Map stat ${i + 1}` });
      text(s, l, { x, y: 5.8, w: 3.8, h: 0.8, fontSize: 14, color: C.text1, valign: "top", objectName: `Map stat label ${i + 1}` });
    });
    note(s, "map");
  };

  const spRows6 = [
    ["RBF SVM", "29 (all)", "94.50 ± 0.50", "0.983", false],
    ["SP-SVM, 2 stages (nested choice)", "2", "94.50 ± 0.38", "0.986", true],
    ["Logistic regression", "29 (all)", "94.14 ± 0.42", "0.985", false],
    ["Linear SVM", "29 (all)", "94.13 ± 0.46", "0.985", false],
    ["SP-SVM, 3 stages, RBF final", "2", "94.13 ± 0.34", "0.959", true],
    ["One-shot 2D SVM projection", "2", "94.12 ± 0.43", "0.965", false],
    ["SP-SVM, 3 stages, logistic final", "2", "94.07 ± 0.34", "0.984", true],
    ["PLS-2 + RBF SVM", "2", "93.16 ± 0.34", "0.967", false],
    ["PCA-2 + RBF SVM", "2", "91.43 ± 0.56", "0.954", false],
  ];
  const spRows16 = [
    ["RBF SVM", "29 (all)", "94.50 ± 0.50", "0.983", false],
    ["SP-SVM, 2 stages (nested choice)", "2", "94.50 ± 0.38", "0.986", true],
    ["Logistic regression", "29 (all)", "94.14 ± 0.42", "0.985", false],
    ["Linear SVM", "29 (all)", "94.13 ± 0.46", "0.985", false],
    ["SP-SVM, 3 stages, RBF final", "2", "94.13 ± 0.34", "0.959", true],
    ["One-shot 2D SVM projection", "2", "94.12 ± 0.43", "0.965", false],
    ["SP-SVM, 3 stages, logistic final", "2", "94.07 ± 0.34", "0.984", true],
    ["SP-SVM, residual 2nd coordinate", "2", "93.92 ± 0.38", "0.961", true],
    ["PLS-3 + RBF SVM", "3", "93.58 ± 0.48", "0.973", false],
    ["LDA-1 + RBF SVM", "1", "93.55 ± 0.54", "0.964", false],
    ["PLS-2 + RBF SVM", "2", "93.16 ± 0.34", "0.967", false],
    ["PCA-3 + RBF SVM", "3", "91.53 ± 0.56", "0.960", false],
    ["PCA-2 + RBF SVM", "2", "91.43 ± 0.56", "0.954", false],
    ["Gaussian naive Bayes", "29 (all)", "89.44 ± 0.70", "0.953", false],
  ];
  SL.results = async () => {
    const s = slideFor("results", "CONTENT");
    title(s, six ? "A two-stage 2D map matches the full RBF SVM" : "All methods on the same 15 gene-disjoint folds");
    const rows = six ? spRows6 : spRows16;
    const rowH = six ? 0.46 : 0.33;
    s.addTable([[hdr("Method"), hdr("Dim.", "center"), hdr("Balanced accuracy (%)", "right"), hdr("ROC-AUC", "right")],
      ...rows.map(([m, d, b, a, hi]) => [cell(m, hi), cell(d, hi, "center"), cell(b, hi, "right"), cell(a, hi, "right")])],
      { x: 0.6, y: 1.4, w: 8.45, colW: [3.85, 1.0, 2.35, 1.25], ...TBL, rowH, objectName: "Results table" });
    [["94.50%", C.accent1, "balanced accuracy of the two-stage SP-SVM (nested choice), equal to the full RBF SVM; three stages: 94.1"],
     ["0.959 → 0.984", C.accent2, "ROC-AUC after switching the final classifier to logistic regression, chosen by nested CV"],
     ["+2.7 / +1.0", C.text2, "balanced accuracy over PCA-2 / PLS-2 for SP-SVM with the RBF final (Holm p < 0.001)"]].forEach(([big, col, small], i) => {
      const y = 1.4 + i * 1.6;
      text(s, big, { x: 9.45, y, w: 3.28, h: 0.6, fontFace: "Cambria", fontSize: 28, bold: true, color: col, objectName: `Takeaway stat ${i + 1}` });
      text(s, small, { x: 9.45, y: y + 0.62, w: 3.28, h: 0.85, fontSize: 14, color: C.text1, valign: "top", objectName: `Takeaway text ${i + 1}` });
    });
    text(s, "10k balanced subsample · 3 audited feature groups · 5-fold gene-disjoint CV × 3 repeats (mean ± sd) · default stage settings · paired Wilcoxon tests, Holm-corrected", { x: 0.6, y: 6.55, w: 12.13, h: 0.3, fontSize: 10, color: C.accent4, objectName: "Results footnote" });
    note(s, "results");
  };

  SL.ranking = async () => {
    const s = slideFor("ranking", "CONTENT");
    title(s, "The ranking gap came from the final classifier");
    card(s, 0.6, 1.5, 4.6, 4.1, C.text2, "Stat card");
    text(s, "0.959 → 0.984", { x: 0.9, y: 2.0, w: 4.0, h: 0.9, fontFace: "Cambria", fontSize: 38, bold: true, color: C.accent1, objectName: "AUC change" });
    text(s, "ROC-AUC on the same 2D map, after changing only the final classifier from an RBF SVM to logistic regression.", { x: 0.9, y: 3.1, w: 4.0, h: 1.5, fontSize: 16, color: C.background1, valign: "top", objectName: "AUC label" });
    text(s, "Full-feature references: RBF SVM 0.983, logistic regression 0.985.", { x: 0.9, y: 4.6, w: 4.0, h: 0.8, fontSize: 14, color: C.accent6, valign: "top", objectName: "AUC reference" });
    s.addTable([[hdr("Final classifier on the map"), hdr("Bal. acc. (%)", "right"), hdr("ROC-AUC", "right"), hdr("Δ AUC (Holm p)", "right")],
      [cell("RBF SVM, C = 1 (baseline)", false), cell("94.13", false, "right"), cell("0.9588", false, "right"), cell("-", false, "right")],
      [cell("RBF SVM, C by inner CV", false), cell("94.12", false, "right"), cell("0.9632", false, "right"), cell("+0.004 (0.0005)", false, "right")],
      [cell("Logistic regression", true), cell("94.07", true, "right"), cell("0.9836", true, "right"), cell("+0.025 (0.0005)", true, "right")]],
      { x: 5.6, y: 1.5, w: 7.13, colW: [2.75, 1.3, 1.15, 1.93], ...TBL, rowH: 0.6, objectName: "Ranking table" });
    text(s, "Balanced accuracy does not change (−0.06 points, Holm p = 0.44). The same 15 gene-disjoint folds and default stage settings throughout.", { x: 5.6, y: 4.2, w: 7.13, h: 0.9, fontSize: 15, color: C.text1, valign: "top", objectName: "Ranking note" });
    note(s, "ranking");
  };

  SL.nested = async () => {
    const s = slideFor("nested", "CONTENT");
    title(s, "Nested CV picks the same final classifier");
    card(s, 0.6, 1.5, 4.6, 3.1, C.background2, "Count card");
    text(s, "15 / 15", { x: 0.9, y: 1.85, w: 4.0, h: 1.0, fontFace: "Cambria", fontSize: 54, bold: true, color: C.accent1, objectName: "Fold count" });
    text(s, "outer folds in which the inner CV chose logistic regression over the RBF SVM", { x: 0.9, y: 3.0, w: 4.0, h: 1.4, fontSize: 16, color: C.text1, valign: "top", objectName: "Fold count label" });
    s.addTable([[hdr("Final classifier"), hdr("Bal. acc. (%)", "right"), hdr("MCC", "right"), hdr("ROC-AUC", "right")],
      [cell("Fixed RBF SVM (C = 1)", false), cell("94.13", false, "right"), cell("0.8820", false, "right"), cell("0.9588", false, "right")],
      [cell("Fixed logistic regression", false), cell("94.07", false, "right"), cell("0.8807", false, "right"), cell("0.9836", false, "right")],
      [cell("Nested choice (inside each fold)", true), cell("94.07", true, "right"), cell("0.8807", true, "right"), cell("0.9836", true, "right")]],
      { x: 5.6, y: 1.5, w: 7.13, colW: [3.1, 1.4, 1.2, 1.43], ...TBL, rowH: 0.6, objectName: "Nested table" });
    card(s, 5.6, 4.2, 7.13, 1.4, C.accent5, "Limit card");
    text(s, [{ text: "Limit: ", options: { bold: true, color: C.text2 } }, { text: "only two final classifiers were compared. Nested tuning of C changes nothing; the stage gamma is not tuned. This confirms the final-classifier choice only.", options: { color: C.text1 } }],
      { x: 5.9, y: 4.2, w: 6.55, h: 1.4, fontSize: 15, valign: "middle", objectName: "Limit text" });
    text(s, "Inner loop: 3 gene-grouped folds inside each outer training fold, scored by ROC-AUC. Outer loop: the same 15 folds as every other run.", { x: 0.6, y: 5.95, w: 12.13, h: 0.5, fontSize: 14, color: C.text1, objectName: "Nested note" });
    note(s, "nested");
  };

  SL.stages = async () => {
    const s = slideFor("stages", "CONTENT");
    title(s, "Fewer stages are better: two stages match the full RBF SVM");
    card(s, 0.6, 1.5, 4.6, 3.6, C.text2, "Stage card");
    text(s, "94.50%", { x: 0.9, y: 1.85, w: 4.0, h: 1.0, fontFace: "Cambria", fontSize: 54, bold: true, color: C.accent1, objectName: "Stage stat" });
    text(s, "two-stage SP-SVM, partition chosen inside each fold (14 of 15 folds chose C | A+P). The full RBF SVM scores 94.50%.", { x: 0.9, y: 3.0, w: 4.0, h: 1.3, fontSize: 16, color: C.background1, valign: "top", objectName: "Stage label" });
    text(s, "+0.43 points over three stages (p < 0.001); ROC-AUC 0.986 against 0.983.", { x: 0.9, y: 4.25, w: 4.0, h: 0.8, fontSize: 14, color: C.accent6, valign: "top", objectName: "Stage sub" });
    s.addTable([[hdr("Partition of the 29 features"), hdr("Bal. acc. (%)", "right"), hdr("ROC-AUC", "right")],
      [cell("1 stage (C+A+P)", false), cell("94.38", false, "right"), cell("0.9856", false, "right")],
      [cell("2 stages (C+A | P)", false), cell("94.19", false, "right"), cell("0.9843", false, "right")],
      [cell("2 stages (C | A+P)", true), cell("94.51", true, "right"), cell("0.9857", true, "right")],
      [cell("3 stages (C | A | P)", false), cell("94.07", false, "right"), cell("0.9836", false, "right")],
      [cell("6 stages (each group halved)", false), cell("93.80", false, "right"), cell("0.9828", false, "right")],
      [cell("Nested choice of the partition", true), cell("94.50", true, "right"), cell("0.9857", true, "right")]],
      { x: 5.6, y: 1.5, w: 7.13, colW: [3.9, 1.7, 1.53], ...TBL, rowH: 0.5, objectName: "Partition table" });
    text(s, "C: conservation · A: allele frequency · P: protein predictors. Logistic final classifier, 15 gene-disjoint folds. The best partition was noticed after seeing the folds, so it was re-chosen by nested CV among five candidates defined by me. It held on three fresh 10k draws and on 30k variants: equal to the RBF SVM, +0.3 to +0.6 over three stages.", { x: 0.6, y: 5.5, w: 12.13, h: 0.9, fontSize: 14, color: C.text1, valign: "top", objectName: "Stage note" });
    note(s, "stages");
  };

  SL.checks = async () => {
    const s = slideFor("checks", "CONTENT");
    title(s, "Further checks do not change the picture");
    const cards = [
      ["ECE 0.015", C.accent3, "predicted probabilities are well calibrated (Brier 0.0465 against 0.0446 for logistic regression)"],
      ["+0.06 to +0.21", C.accent2, "points: random splits against gene-disjoint splits, so gene leakage is small"],
      ["−1.4 points", C.accent1, "without the missing-value indicators, for every method: the model uses missingness"],
      ["89.6%", C.text2, "SVM-RFE keeping 2 features (3: 90.8%), far below the 2D map that combines all 29"],
      ["≤ 0.08 pts", C.accent2, "change from nested tuning of C and gamma, for the baselines and for SP-SVM"],
      ["30k variants", C.accent3, "every method gains 0.1 to 0.3 points and the gaps stay; WDBC shows the same pattern"],
    ];
    cards.forEach(([big, col, small], i) => {
      const x = 0.6 + (i % 3) * 4.165, y = 1.5 + Math.floor(i / 3) * 2.55;
      card(s, x, y, 3.8, 2.3, C.background2, `Check card ${i + 1}`);
      text(s, big, { x: x + 0.3, y: y + 0.25, w: 3.2, h: 0.8, fontFace: "Cambria", fontSize: 30, bold: true, color: col, objectName: `Check stat ${i + 1}` });
      text(s, small, { x: x + 0.3, y: y + 1.1, w: 3.2, h: 1.1, fontSize: 14, color: C.text1, valign: "top", objectName: `Check text ${i + 1}` });
    });
    text(s, "Same 10k subsample and 15 gene-disjoint folds unless stated; details in the detailed report, Sections 4.8 and 4.9.", { x: 0.6, y: 6.6, w: 12.13, h: 0.3, fontSize: 10, color: C.accent4, objectName: "Checks note" });
    note(s, "checks");
  };

  SL.ablations = async () => {
    const s = slideFor("ablations", "CONTENT");
    title(s, "With three stages, no design change helped");
    const R = [
      ["Linear stages (D1), axis repeated", "−0.28 (p = 0.002)", "+0.006", "Map collapses to 1D: coordinates correlate at 1.00"],
      ["Cross-fitting off (D2)", "−0.18 (n.s.)", "−0.003 (p = 0.03)", "Small loss: keep cross-fitting"],
      ["Residual 2nd coordinate (D4)", "−0.21 (p = 0.02)", "+0.0025 (p = 0.02)", "Axis correlation 0.92 → −0.02, but costs accuracy"],
      ["Orthogonal 2nd axis (D1, D4)", "−0.18 to −0.38 (p < 0.05)", "−0.0093 to +0.0061", "RBF stages: corr 0.86; linear stages: 0.98; all worse"],
      ["Five other group orders (D3)", "−0.09 to +0.15 (n.s.)", "−0.004 to +0.002", "Order barely matters"],
      ["d = 3 or 4 (D6, logistic final)", "+0.01 / +0.00 (n.s.)", "+0.0000 / +0.0001 (n.s.)", "Extra axes repeat the first"],
    ];
    s.addTable([[hdr("Change"), hdr("Δ balanced acc. (pts)", "right"), hdr("Δ ROC-AUC", "right"), hdr("Reading")],
      ...R.map(([a, b, c, d]) => [cell(a, false), cell(b, false, "right"), cell(c, false, "right"), cell(d, false)])],
      { x: 0.6, y: 1.4, w: 12.13, colW: [3.5, 2.6, 2.1, 3.93], ...TBL, rowH: 0.6, objectName: "Ablation table" });
    text(s, "Differences against the matching baseline on the same 15 folds; p values are Holm-corrected; n.s. = not significant. D1 to D6 are the design choices of the proposal. Exploratory, default hyperparameters.", { x: 0.6, y: 6.05, w: 12.13, h: 0.7, fontSize: 14, color: C.text1, valign: "top", objectName: "Ablation note" });
    note(s, "ablations");
  };

  SL.clean = async () => {
    const s = slideFor("clean", "CONTENT");
    title(s, "On the cleaned data the two-stage map is still best, and new features add nothing");
    const R = [
      ["Linear SVM, 29 features", "94.52", "0.9877", "+0.12 (n.s.)"],
      ["RBF-SVM, 29 / 48 features", "94.40 / 94.47", "0.9843 / 0.9854", "0 / +0.06 (n.s.)"],
      ["SP-SVM, 3 stages C, A, P", "94.32", "0.9861", "−0.09 (n.s.)"],
      ["SP-SVM, 2 stages C | A+P", "94.62", "0.9880", "+0.21 (p = 0.024)"],
      ["SP-SVM, 2 stages C | A+P+S (substitution)", "94.61", "0.9878", "+0.21 (p = 0.028)"],
      ["Stage gamma ×0.25 … ×4 (nested choice)", "94.54 … 94.60 (94.61)", "0.9876 … 0.9878", "flat"],
    ];
    s.addTable([[hdr("Method (clean 10k, 15 folds)"), hdr("Balanced acc. (%)", "right"), hdr("ROC-AUC", "right"), hdr("Δ vs RBF-SVM (Holm p)", "right")],
      ...R.map(([a, b, c, d]) => [cell(a, false), cell(b, false, "right"), cell(c, false, "right"), cell(d, false, "right")])],
      { x: 0.6, y: 1.5, w: 12.13, colW: [5.0, 2.6, 2.1, 2.43], ...TBL, rowH: 0.6, objectName: "Clean benchmark table" });
    text(s, "Clean set: 199,011 missense variants with at least one star on the primary transcript (60,072 pathogenic, 138,939 benign, 15,052 genes). S: 19 amino-acid substitution features (BLOSUM62, Grantham, hydropathy, volume, charge, flags). Stage-wise AUC of the stage score on unseen genes (one fold): 0.893, 0.949, 0.979, 0.983.", { x: 0.6, y: 5.9, w: 12.13, h: 0.9, fontSize: 12, color: C.accent4, valign: "top", objectName: "Clean note" });
    note(s, "clean");
  };

  SL.limits = async () => {
    const s = slideFor("limits", "CONTENT");
    title(s, "What the results do and do not show yet");
    const cols = [
      [FaCheckCircle, C.accent3, "Shown", ["With two stages a 2D map matches the full RBF SVM (94.5%)", "Its ranking matches the linear models with a logistic final", "Both choices hold under nested CV", "Gene-disjoint evaluation throughout"]],
      [FaExclamationTriangle, C.accent1, "Still open", ["One 10k subsample (30k agrees); partitions chosen by the author", "Stage gamma tuned and substitution features added: no gain", "Non-missense variants removed by the cleaning standard", "Uncertain variants dropped: no ground truth"]],
    ];
    for (let i = 0; i < 2; i++) {
      const [Icon, col, head, items] = cols[i];
      const x = 0.6 + i * 6.18;
      card(s, x, 1.5, 5.95, 4.3, C.background2, `Limits card ${i + 1}`);
      s.addShape(pres.shapes.OVAL, { x: x + 0.35, y: 1.8, w: 0.7, h: 0.7, fill: { color: col }, line: { color: col }, objectName: `Icon circle ${i + 1}` });
      s.addImage({ data: await iconPng(Icon), x: x + 0.52, y: 1.97, w: 0.36, h: 0.36, altText: head, objectName: `Icon ${i + 1}` });
      text(s, head, { x: x + 1.25, y: 1.8, w: 4.4, h: 0.7, fontSize: 22, bold: true, color: C.text2, valign: "middle", objectName: `Limits head ${i + 1}` });
      text(s, items.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < items.length - 1, paraSpaceAfter: 10 } })),
        { x: x + 0.35, y: 2.8, w: 5.3, h: 2.9, fontSize: 16, color: C.text1, valign: "top", objectName: `Limits list ${i + 1}` });
    }
    note(s, "limits");
  };

  SL.next = async () => {
    const s = slideFor("next", "CLOSING");
    if (six) {
      title(s, "Where it stands, and what comes next");
      const left = [["Helped", C.accent1, "A logistic final classifier (ROC-AUC 0.959 → 0.984) and two stages instead of three (94.50%, equal to the full RBF SVM), both chosen inside the training folds."],
        ["No gain", C.accent2, "Linear stages, no cross-fitting, a residual or orthogonal second coordinate, d = 3 or 4, other group orders, tuning."],
        ["Checks", C.accent6, "Probabilities well calibrated; missing indicators worth 1.4 points; random splits only 0.1 to 0.2 points higher; the same pattern on a second dataset."]];
      left.forEach(([h, col, b], i) => {
        const y = 1.5 + i * 1.3;
        text(s, h, { x: 0.6, y, w: 5.7, h: 0.4, fontSize: 20, bold: true, color: col, objectName: `Learned head ${i + 1}` });
        text(s, b, { x: 0.6, y: y + 0.42, w: 5.7, h: 0.8, fontSize: 15, color: C.background2, valign: "top", objectName: `Learned text ${i + 1}` });
      });
      const plan = [["By 26 Nov", "Progress report; clean-data benchmark."],
        ["Done since", "Clean data (199,011), substitution features and stage gamma: no gain; stage-wise analysis."],
        ["17 or 24 Dec", "Final presentation, then the final report."]];
      plan.forEach(([w, t], i) => {
        const y = 1.5 + i * 1.3;
        s.addShape(pres.shapes.OVAL, { x: 6.9, y: y + 0.05, w: 0.55, h: 0.55, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `Plan circle ${i + 1}` });
        text(s, String(i + 1), { x: 6.9, y: y + 0.05, w: 0.55, h: 0.55, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", objectName: `Plan number ${i + 1}` });
        text(s, w, { x: 7.7, y, w: 5.0, h: 0.4, fontSize: 20, bold: true, color: C.background1, objectName: `Plan when ${i + 1}` });
        text(s, t, { x: 7.7, y: y + 0.42, w: 5.0, h: 0.8, fontSize: 15, color: C.background2, valign: "top", objectName: `Plan what ${i + 1}` });
      });
    } else {
      title(s, "Next: final figures, then the deliverables");
      const plan = [["Done since", "Clean data, substitution features, stage gamma, stage-wise analysis (see the clean-data slide)."],
        ["December", "Final figures: accuracy against dimension, ablation bars. Optional: small local-LLM exploration."],
        ["17 or 24 Dec", "Final presentation, then the final report in the elsarticle template."]];
      s.addShape(pres.shapes.LINE, { x: 0.95, y: 2.0, w: 8.33, h: 0, line: { color: THEME.colors.accent6, width: 1.5 }, objectName: "Timeline line" });
      plan.forEach(([w, t], i) => {
        const x = 0.6 + i * 4.165;
        s.addShape(pres.shapes.OVAL, { x, y: 1.65, w: 0.7, h: 0.7, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `Plan circle ${i + 1}` });
        text(s, String(i + 1), { x, y: 1.65, w: 0.7, h: 0.7, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle", objectName: `Plan number ${i + 1}` });
        text(s, w, { x, y: 2.6, w: 3.8, h: 0.5, fontSize: 22, bold: true, color: C.background1, objectName: `Plan when ${i + 1}` });
        text(s, t, { x, y: 3.15, w: 3.6, h: 2.0, fontSize: 15, color: C.background2, valign: "top", objectName: `Plan what ${i + 1}` });
      });
    }
    text(s, "Thank you", { x: 0.6, y: 5.7, w: 12.13, h: 0.7, fontFace: "Cambria", fontSize: 32, bold: true, color: C.background1, objectName: "Thanks" });
    note(s, "next");
  };

  let last = null;
  for (const id of order) {
    if (SECTION[id] !== last) { pres.addSection({ title: SECTION[id] }); last = SECTION[id]; }
    await SL[id]();
  }
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  const md = [`# SP-SVM mid-term: ${kind}-slide deck, slide titles and speaker notes`, "", `Built by docs/mid_report_deck/build_decks.js. File: docs/SPSVM_mid_report_${kind}slides.pptx.`, ""];
  log.forEach((e, i) => md.push(`## Slide ${i + 1}: ${e.title}`, "", e.notes, ""));
  fs.writeFileSync(path.join(ROOT, "docs", `mid_report_slides_${kind}.md`), md.join("\n"));
  console.log("wrote", OUT, log.length, "slides");
}

(async () => { await buildDeck("6"); await buildDeck("16"); })().catch((e) => { console.error(e); process.exit(1); });
