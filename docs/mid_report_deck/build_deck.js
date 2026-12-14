// Builds docs/SPSVM_mid_report.pptx from docs/mid_report_slides.md content and figures/.
// Run: NODE_PATH=<dir with pptxgenjs, react-icons, react, react-dom, sharp> node docs/mid_report_deck/build_deck.js <path to pptx skill>
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const { FaBalanceScale, FaEyeSlash, FaSyncAlt } = require("react-icons/fa");

const SKILL = process.argv[2];
const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
const ROOT = path.resolve(__dirname, "..", "..");
const FIG = (f) => path.join(ROOT, "figures", f);
const ASSET = (f) => path.join(__dirname, "assets", f);
const OUT = path.join(ROOT, "docs", "SPSVM_mid_report.pptx");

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

const NOTES = {
  cover: "Hello, I'm Doruk. My project asks one question: can we classify disease-causing genetic variants with a model whose decision you can actually look at, a two-dimensional map, without giving up accuracy? I'll explain why that's worth doing, how the method works, and what the first results show.",
  problem: "When a patient's genome is sequenced, we find thousands of variants. Most are harmless and a few cause disease, and the clinician needs to know which is which. Missense variants are among the hardest cases: they change a single amino acid, so the protein is still made, just slightly different.\n\nClinVar is the main public database for this. About 2.4 million germline variants in it are of uncertain significance. That's more than all the pathogenic, likely pathogenic, benign and likely benign variants put together. Each of those is a result that couldn't be acted on. Computational predictors are one of the main tools for closing that gap.",
  why: "So why build another classifier, when tools like REVEL or AlphaMissense already report very high accuracy? There are three reasons.\n\nFirst, clinical guidelines count a computational score only as supporting evidence, the weakest level. One reason is that you can't see why a tool said what it said.\n\nSecond, most strong predictors are black boxes. The ensemble tools are built on top of other tools, so the same evidence ends up counted more than once.\n\nThird, circularity. Many tools were trained on ClinVar or HGMD labels. Test them on ClinVar and they are partly being tested on their own training data, so the numbers look better than they are. Grimm and colleagues showed this in 2015. In my data, 6 of the 18 protein predictors were trained that way.\n\nSo my goal is not to beat their accuracy. It is a decision you can read, built evidence by evidence on a 2D map, and an honest measurement of what that costs.",
  data: "The data is my own ClinVar export: germline missense variants with at least one review star and no conflicting classifications. I annotated it with OpenCRAVAT, using 184 annotators. That gives about 210 thousand variants, 62 thousand pathogenic and 147 thousand benign, across 15 thousand genes.\n\nFrom the annotations I built three evidence groups: conservation across species, how common the variant is in the population, and eight protein-level predictors that passed my circularity audit.\n\nOne surprise: allele frequency is missing for 59 percent of pathogenic variants, but only 6 percent of benign ones. A variant never seen in healthy people is suspicious, so I keep missing as information. Experiments use a balanced subsample of ten thousand variants, and I always split by gene, so test genes are never seen in training.",
  method: "Here is the method. Instead of putting all the features into one model, I go one evidence group at a time.\n\nStage one trains an SVM on conservation only. For every variant it gives two numbers. The first is the SVM's score: how pathogenic conservation alone says it is. The second is another direction that keeps information the score misses. So each variant becomes a point on a 2D map.\n\nStage two takes that point plus the allele-frequency features, trains a new SVM, and again outputs a 2D point. Stage three does the same with the protein predictors. A final SVM draws the boundary on the last map, shown on the right for genes the model never saw: benign on the left, pathogenic on the right.\n\nTwo details keep this honest. The scores passed between stages are out-of-fold, so no stage learns from over-confident training scores. And every split is by gene.",
  results: "These are the results, with every method on the same fifteen gene-disjoint folds.\n\nThe full RBF SVM on all 29 features reaches 94.5 percent balanced accuracy. SP-SVM, using only a two-dimensional map, reaches 94.1. That's the same as logistic regression and the linear SVM, and only 0.4 points below the full RBF SVM.\n\nAgainst other ways of getting down to two or three dimensions, it does better: 2.7 points above PCA, one point above PLS, and half a point above LDA, all significant after correction. A one-shot 2D SVM projection ties with it on accuracy. The difference is that SP-SVM shows the evidence stage by stage.\n\nIts weak point is ranking: ROC-AUC is 0.96, below PLS at 0.97. Part of the reason is that the two map coordinates were 92 percent correlated. A residual second coordinate removes that correlation, but doesn't close the gap yet. All of this is with default settings, before any tuning.",
  next: "Next, I'll tune the hyperparameters with nested cross-validation, which the protocol requires, and scale beyond the ten-thousand subsample.\n\nIn December come the design studies. The first is the second coordinate, since that's where the ranking gap comes from. After that: linear versus kernel stages, the order of the groups, and how to handle missing groups, which the allele-frequency finding makes important.\n\nAt the end I'll place the uncertain variants on the learned map: that's the use case I started with. Thank you.",
};

async function iconPng(Icon, color = "#FFFFFF") {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Icon, { color, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
  pres.title = "Sequential Projection SVM: mid-term progress";
  pres.author = "Doruk Topcu";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  const footer = (color) => [
    { text: { text: FOOTER, options: { x: 0.6, y: 6.98, w: 9.5, h: 0.3, fontSize: 10, color, margin: 0 } } },
  ];
  const titlePh = (color) => ({
    placeholder: {
      options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.13, h: 0.95, fontSize: 30, bold: true, color, align: "left", valign: "top", margin: 0 },
      text: "",
    },
  });

  pres.defineSlideMaster({
    title: "COVER",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.7, w: 7.9, h: 2.3, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "bottom", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "subtitle", type: "body", x: 0.6, y: 4.25, w: 7.9, h: 0.5, fontSize: 20, color: C.accent6, margin: 0 }, text: "" } },
      { placeholder: { options: { name: "byline", type: "body", x: 0.6, y: 4.85, w: 7.9, h: 0.45, fontSize: 16, color: C.background2, margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: C.background1 },
    objects: [titlePh(C.text2), ...footer(C.accent4)],
    slideNumber: { x: 12.23, y: 6.98, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right", margin: 0 },
  });
  pres.defineSlideMaster({
    title: "CLOSING",
    background: { color: C.text2 },
    objects: [titlePh(C.background1), ...footer(C.accent6)],
    slideNumber: { x: 12.23, y: 6.98, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6, align: "right", margin: 0 },
  });

  const card = (slide, x, y, w, h, fill, name) =>
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name });
  const text = (slide, t, opts) => slide.addText(t, { isTextBox: true, margin: 0, ...opts });

  // 1. Cover
  pres.addSection({ title: "Opening" });
  let s = pres.addSlide({ masterName: "COVER", sectionTitle: "Opening" });
  s.addText("Sequential Projection SVM: classifying missense variants on an interpretable 2D map", { placeholder: "title" });
  s.addText("CMP730 Pattern Classification · Mid-term progress", { placeholder: "subtitle" });
  s.addText("Doruk Topcu · Hacettepe University · November 2026", { placeholder: "byline" });
  card(s, 8.95, 1.55, 3.85, 3.55, C.background1, "Map card");
  s.addImage({ path: ASSET("final_map_panel.png"), x: 9.07, y: 1.67, w: 3.61, h: 2.94, altText: "SP-SVM final 2D map of held-out variants: benign (blue) left, pathogenic (orange) right, with the decision boundary", objectName: "Final map" });
  text(s, "Held-out variants on the learned 2D map", { x: 9.07, y: 4.66, w: 3.61, h: 0.3, fontSize: 11, color: C.accent4, align: "center", objectName: "Map caption" });
  s.addNotes(NOTES.cover);

  // 2. Problem
  pres.addSection({ title: "Motivation" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Motivation" });
  s.addText("Most ClinVar variants still have no clinical answer", { placeholder: "title" });
  text(s, "A missense variant changes a single amino acid. Is that change disease-causing or harmless?", { x: 0.6, y: 1.4, w: 12.13, h: 0.45, fontSize: 18, color: C.text1, objectName: "Question" });
  const stats = [
    ["2.42 M", "variants of uncertain significance (VUS)", true],
    ["0.45 M", "pathogenic or likely pathogenic", false],
    ["1.51 M", "benign or likely benign", false],
  ];
  stats.forEach(([num, label, hi], i) => {
    const x = 0.6 + i * 4.165;
    card(s, x, 2.2, 3.8, 2.75, hi ? C.text2 : C.background2, `Stat card ${i + 1}`);
    text(s, num, { x: x + 0.35, y: 2.55, w: 3.1, h: 1.2, fontFace: "Cambria", fontSize: 60, bold: true, color: hi ? C.accent1 : C.text2, objectName: `Stat ${i + 1}` });
    text(s, label, { x: x + 0.35, y: 3.85, w: 3.1, h: 0.8, fontSize: 16, color: hi ? C.background1 : C.text1, valign: "top", objectName: `Stat label ${i + 1}` });
  });
  text(s, "Uncertain variants outnumber all definitive classifications combined.", { x: 0.6, y: 5.35, w: 12.13, h: 0.5, fontSize: 22, bold: true, color: C.text2, objectName: "Takeaway" });
  text(s, "Source: ClinVar germline variants, web search filter panel, October 2026 (all variant types).", { x: 0.6, y: 6.45, w: 12.13, h: 0.3, fontSize: 10, color: C.accent4, objectName: "Source" });
  s.addNotes(NOTES.problem);

  // 3. Why improve
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Motivation" });
  s.addText("Existing predictors score well, but a score is not enough", { placeholder: "title" });
  const reasons = [
    [FaBalanceScale, C.accent1, "Treated as weak evidence", "Clinical guidelines count computational predictions only as supporting evidence (ACMG/AMP criteria PP3/BP4)."],
    [FaEyeSlash, C.accent2, "A black box", "One number per variant, with no view of which evidence drove it. Ensembles reuse other tools, so evidence is counted twice."],
    [FaSyncAlt, C.accent3, "Inflated by circularity", "Many tools were trained on ClinVar or HGMD labels, so testing them on ClinVar overstates accuracy. 6 of the 18 predictors in our data were."],
  ];
  for (let i = 0; i < reasons.length; i++) {
    const [Icon, col, head, body] = reasons[i];
    const x = 0.6 + i * 4.165;
    card(s, x, 1.5, 3.8, 3.55, C.background2, `Reason card ${i + 1}`);
    s.addShape(pres.shapes.OVAL, { x: x + 0.35, y: 1.8, w: 0.8, h: 0.8, fill: { color: col }, line: { color: col }, objectName: `Icon circle ${i + 1}` });
    s.addImage({ data: await iconPng(Icon), x: x + 0.53, y: 1.98, w: 0.44, h: 0.44, altText: head, objectName: `Icon ${i + 1}` });
    text(s, head, { x: x + 0.35, y: 2.8, w: 3.1, h: 0.45, fontSize: 20, bold: true, color: C.text2, objectName: `Reason head ${i + 1}` });
    text(s, body, { x: x + 0.35, y: 3.3, w: 3.1, h: 1.6, fontSize: 15, color: C.text1, valign: "top", objectName: `Reason body ${i + 1}` });
  }
  card(s, 0.6, 5.35, 12.13, 0.85, C.text2, "Goal band");
  text(s, [
    { text: "Goal: ", options: { bold: true, color: C.accent1 } },
    { text: "not a higher score, but a decision you can inspect, at almost no cost in accuracy.", options: { bold: true, color: C.background1 } },
  ], { x: 0.95, y: 5.35, w: 11.5, h: 0.85, fontSize: 20, valign: "middle", objectName: "Goal" });
  text(s, "Richards et al., Genet Med 2015 (ACMG/AMP guidelines) · Grimm et al., Hum Mutat 2015 (circularity) · own audit of 18 predictors", { x: 0.6, y: 6.45, w: 12.13, h: 0.3, fontSize: 10, color: C.accent4, objectName: "References" });
  s.addNotes(NOTES.why);

  // 4. Data
  pres.addSection({ title: "Data and method" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and method" });
  s.addText("209,640 ClinVar missense variants, annotated with 184 tools", { placeholder: "title" });
  [["62,320", "pathogenic / likely pathogenic", C.accent1], ["147,301", "benign / likely benign", C.accent2], ["15,203", "genes", C.text2]].forEach(([num, label, col], i) => {
    const y = 1.5 + i * 1.3;
    text(s, num, { x: 0.6, y, w: 3.4, h: 0.75, fontFace: "Cambria", fontSize: 40, bold: true, color: col, objectName: `Data stat ${i + 1}` });
    text(s, label, { x: 0.6, y: y + 0.72, w: 3.4, h: 0.35, fontSize: 15, color: C.text1, objectName: `Data stat label ${i + 1}` });
  });
  text(s, "Three evidence groups", { x: 4.6, y: 1.5, w: 8.13, h: 0.4, fontSize: 18, bold: true, color: C.text2, objectName: "Groups heading" });
  const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
  s.addTable([
    [hdr("Group"), hdr("Features"), hdr("What it measures")],
    ["Conservation", "9", "how strongly the position is preserved across species"],
    ["Allele frequency", "12", "how common the variant is in healthy populations"],
    ["Protein predictors", "8", "only tools that passed the circularity audit"],
  ], { x: 4.6, y: 1.95, w: 8.13, colW: [2.2, 1.1, 4.83], fontSize: 14, fontFace: "Calibri", color: C.text1, border: { type: "solid", pt: 0.75, color: "D5DCE4" }, rowH: 0.4, objectName: "Groups table" });
  card(s, 4.6, 3.85, 8.13, 1.5, C.background2, "Missingness callout");
  text(s, "59%", { x: 4.9, y: 4.0, w: 1.35, h: 0.75, fontFace: "Cambria", fontSize: 36, bold: true, color: C.accent1, objectName: "Missing P" });
  text(s, "pathogenic", { x: 4.9, y: 4.75, w: 1.35, h: 0.35, fontSize: 14, color: C.text1, objectName: "Missing P label" });
  text(s, "6%", { x: 6.35, y: 4.0, w: 1.2, h: 0.75, fontFace: "Cambria", fontSize: 36, bold: true, color: C.accent2, objectName: "Missing B" });
  text(s, "benign", { x: 6.35, y: 4.75, w: 1.2, h: 0.35, fontSize: 14, color: C.text1, objectName: "Missing B label" });
  text(s, "have no allele-frequency data at all. A variant never seen in healthy people is suspicious, so “missing” is kept as information.", { x: 7.75, y: 3.95, w: 4.75, h: 1.3, fontSize: 15, color: C.text1, valign: "middle", objectName: "Missing text" });
  text(s, [
    { text: "Experiments: ", options: { bold: true, color: C.text2 } },
    { text: "a balanced subsample of 10,000 variants (5,000 per class, 3,975 genes), always split by gene.", options: { color: C.text1 } },
  ], { x: 0.6, y: 5.75, w: 12.13, h: 0.45, fontSize: 16, objectName: "Experiments line" });
  s.addNotes(NOTES.data);

  // 5. Method
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and method" });
  s.addText("SP-SVM builds a 2D map one evidence group at a time", { placeholder: "title" });
  s.addImage({ path: FIG("method_diagram.png"), x: 0.6, y: 1.45, w: 8.0, h: 2.875, altText: "SP-SVM pipeline: three stages, one per evidence group, each passing a 2D point to the next; a final SVM classifies the last 2D point", objectName: "Method diagram" });
  s.addImage({ path: ASSET("final_map_panel.png"), x: 9.07, y: 1.4, w: 3.66, h: 2.98, altText: "Final SP-SVM map of held-out variants with the decision boundary", objectName: "Final map" });
  [["Benign", C.accent2, 9.3], ["Pathogenic", C.accent1, 10.75]].forEach(([lab, col, x]) => {
    s.addShape(pres.shapes.OVAL, { x, y: 4.52, w: 0.16, h: 0.16, fill: { color: col }, line: { color: col }, objectName: `Legend dot ${lab}` });
    text(s, lab, { x: x + 0.24, y: 4.45, w: 1.2, h: 0.3, fontSize: 12, color: C.text1, objectName: `Legend ${lab}` });
  });
  text(s, "Final map, held-out genes (n = 1,963)", { x: 9.07, y: 4.8, w: 3.66, h: 0.3, fontSize: 11, color: C.accent4, align: "center", objectName: "Map caption" });
  const steps = [
    "Each stage trains an SVM on the previous 2D point plus the next evidence group, and outputs a new 2D point.",
    "A final SVM draws the decision boundary on the last map (right: genes never seen in training).",
    "Scores passed between stages are out-of-fold, and every split is by gene.",
  ];
  steps.forEach((t, i) => {
    const x = 0.6 + i * 4.165;
    s.addShape(pres.shapes.OVAL, { x, y: 5.3, w: 0.5, h: 0.5, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: `Step circle ${i + 1}` });
    text(s, String(i + 1), { x, y: 5.3, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", objectName: `Step number ${i + 1}` });
    text(s, t, { x: x + 0.65, y: 5.25, w: 3.15, h: 1.2, fontSize: 15, color: C.text1, valign: "top", objectName: `Step text ${i + 1}` });
  });
  s.addNotes(NOTES.method);

  // 6. Results
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("SP-SVM in 2D matches linear models, beats PCA, PLS and LDA", { placeholder: "title" });
  const rows = [
    ["RBF SVM", "29 (all)", "94.50 ± 0.50", "0.983", false],
    ["Logistic regression", "29 (all)", "94.14 ± 0.42", "0.985", false],
    ["Linear SVM", "29 (all)", "94.13 ± 0.46", "0.985", false],
    ["SP-SVM", "2", "94.13 ± 0.34", "0.959", true],
    ["SP-SVM, residual 2nd coordinate", "2", "93.92 ± 0.38", "0.961", true],
    ["One-shot 2D SVM projection", "2", "94.12 ± 0.43", "0.965", false],
    ["PLS-3 + RBF SVM", "3", "93.58 ± 0.48", "0.973", false],
    ["LDA-1 + RBF SVM", "1", "93.55 ± 0.54", "0.964", false],
    ["PLS-2 + RBF SVM", "2", "93.16 ± 0.34", "0.967", false],
    ["PCA-2 + RBF SVM", "2", "91.43 ± 0.56", "0.954", false],
    ["Gaussian naive Bayes", "29 (all)", "89.44 ± 0.70", "0.953", false],
  ];
  const cell = (t, hi, align) => ({ text: t, options: { bold: hi, fill: { color: hi ? THEME.colors.accent5 : THEME.colors.lt1 }, align } });
  s.addTable([
    [hdr("Method"), { ...hdr("Dimensions"), options: { ...hdr("").options, align: "center" } }, { ...hdr("Balanced accuracy (%)"), options: { ...hdr("").options, align: "right" } }, { ...hdr("ROC-AUC"), options: { ...hdr("").options, align: "right" } }],
    ...rows.map(([m, d, b, a, hi]) => [cell(m, hi, "left"), cell(d, hi, "center"), cell(b, hi, "right"), cell(a, hi, "right")]),
  ], { x: 0.6, y: 1.4, w: 8.45, colW: [3.75, 1.35, 2.15, 1.2], fontSize: 14, fontFace: "Calibri", color: C.text1, border: { type: "solid", pt: 0.5, color: "D5DCE4" }, rowH: 0.37, valign: "middle", objectName: "Results table" });
  const takeaways = [
    ["0.4 pts", C.accent1, "below the full RBF SVM, with a 2D map instead of 29 features"],
    ["+2.7 / +1.0", C.accent2, "over PCA-2 / PLS-2 (Holm p < 0.001); tied best of all 1–3D methods"],
    ["0.96 vs 0.97", C.text2, "weak point: ranking (ROC-AUC) against PLS-2, next to fix"],
  ];
  takeaways.forEach(([big, col, small], i) => {
    const y = 1.4 + i * 1.5;
    text(s, big, { x: 9.45, y, w: 3.28, h: 0.6, fontFace: "Cambria", fontSize: 28, bold: true, color: col, objectName: `Takeaway stat ${i + 1}` });
    text(s, small, { x: 9.45, y: y + 0.6, w: 3.28, h: 0.75, fontSize: 14, color: C.text1, valign: "top", objectName: `Takeaway text ${i + 1}` });
  });
  text(s, "Preliminary: 10k balanced subsample · 3 audited feature groups · 5-fold gene-disjoint CV × 3 repeats (mean ± sd) · default hyperparameters · paired Wilcoxon tests, Holm-corrected", { x: 0.6, y: 6.55, w: 12.13, h: 0.3, fontSize: 10, color: C.accent4, objectName: "Results footnote" });
  s.addNotes(NOTES.results);

  // 7. Next steps
  pres.addSection({ title: "Next steps" });
  s = pres.addSlide({ masterName: "CLOSING", sectionTitle: "Next steps" });
  s.addText("Next: tune, fix the ranking, then the design studies", { placeholder: "title" });
  const plan = [
    ["By 26 Nov", "Hyperparameter tuning with nested CV. Scale beyond the 10k subsample. Progress report."],
    ["December", "Design studies: the second coordinate and ranking, linear vs RBF stages, cross-fitting, group order, missing groups, 2D vs 3D. Uncertain variants on the map; calibration."],
    ["17 or 24 Dec", "Final presentation, then the final report in the elsarticle template."],
  ];
  s.addShape(pres.shapes.LINE, { x: 0.95, y: 2.0, w: 8.33, h: 0, line: { color: THEME.colors.accent6, width: 1.5 }, objectName: "Timeline line" });
  plan.forEach(([when, what], i) => {
    const x = 0.6 + i * 4.165;
    s.addShape(pres.shapes.OVAL, { x, y: 1.65, w: 0.7, h: 0.7, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `Plan circle ${i + 1}` });
    text(s, String(i + 1), { x, y: 1.65, w: 0.7, h: 0.7, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle", objectName: `Plan number ${i + 1}` });
    text(s, when, { x, y: 2.6, w: 3.8, h: 0.5, fontSize: 22, bold: true, color: C.background1, objectName: `Plan when ${i + 1}` });
    text(s, what, { x, y: 3.15, w: 3.6, h: 2.0, fontSize: 15, color: C.background2, valign: "top", objectName: `Plan what ${i + 1}` });
  });
  text(s, "Thank you", { x: 0.6, y: 5.6, w: 12.13, h: 0.7, fontFace: "Cambria", fontSize: 32, bold: true, color: C.background1, objectName: "Thanks" });
  s.addNotes(NOTES.next);

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });
