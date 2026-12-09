// Builds the presentation from results/metrics.json, results/tables and results/figures.
// Run from the project folder:  NODE_PATH=<folder with pptxgenjs> node presentation/build_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const FIG = (n) => path.join(ROOT, "results", "figures", `${n}.png`);
const M = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "metrics.json"), "utf8"));
const OUT = path.join(__dirname, "BDG2_building_use_presentation.pptx");
const APPLY_THEME = process.env.APPLY_THEME_JS;

const f2 = (x) => Number(x).toFixed(2);
const f3 = (x) => Number(x).toFixed(3);
const pct = (x) => `${Math.round(Number(x) * 100)}%`;
const res = (model, scheme) => M.main_results[`${model} | ${scheme}`];
const RF_R = res("Random forest", "Random 5-fold CV"), RF_L = res("Random forest", "Leave-one-site-out");
const LR_R = res("Logistic regression", "Random 5-fold CV"), LR_L = res("Logistic regression", "Leave-one-site-out");
const GAP = M.gaps["Random forest"];

function pngSize(file) {                       // width/height from the PNG header
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function fitImage(slide, name, x, y, maxW, maxH, alt) {
  const { w, h } = pngSize(FIG(name));
  const scale = Math.min(maxW / w, maxH / h);
  const W = w * scale, H = h * scale;
  slide.addImage({ path: FIG(name), x: x + (maxW - W) / 2, y: y + (maxH - H) / 2, w: W, h: H,
                   altText: alt, objectName: name });
}

const THEME = {
  name: "Load Shape",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2A2F", lt1: "FFFFFF", dk2: "0F3D3E", lt2: "EAF2F1",
    accent1: "0F6E6E", accent2: "F2A541", accent3: "2A78D6", accent4: "EB6834",
    accent5: "1BAF7A", accent6: "E87BA4", hlink: "0F6E6E", folHlink: "52514E",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";                   // 13.33 x 7.5 in
pres.author = "Aashish Acharya";
pres.title = "Cross-Site Classification of Building Use from Electricity Load Shapes";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.7, w: 11.9, h: 2.2,
        fontSize: 40, bold: true, color: C.background1, valign: "bottom", fontFace: "Cambria" },
        text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 4.15, w: 11.9, h: 2.4,
        fontSize: 18, color: C.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  slideNumber: { x: 12.35, y: 6.95, w: 0.5, h: 0.3, fontSize: 10, color: "8A8985" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85,
        fontSize: 30, bold: true, color: C.text2, valign: "middle", fontFace: "Cambria" }, text: "" } },
    { text: { text: "Aashish Acharya  ·  CSC 6740 Data Mining  ·  Fall 2026",
        options: { x: 0.6, y: 6.95, w: 8, h: 0.3, fontSize: 10, color: "8A8985" } } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION_DARK",
  background: { color: C.text2 },
  slideNumber: { x: 12.35, y: 6.95, w: 0.5, h: 0.3, fontSize: 10, color: "B8C9C7" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85,
        fontSize: 30, bold: true, color: C.background1, valign: "middle", fontFace: "Cambria" }, text: "" } },
  ],
});

// ---------------------------------------------------------------- helpers
const tb = (slide, text, opts) => slide.addText(text, { isTextBox: true, margin: 0, ...opts });
function card(slide, x, y, w, h, fill = C.background2, name = "card") {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12,
    fill: { color: fill }, line: { color: fill }, objectName: name });
}
function numberBadge(slide, x, y, n, fill = C.accent1) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.5, h: 0.5, fill: { color: fill }, line: { color: fill } });
  tb(slide, String(n), { x, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1,
    align: "center", valign: "middle" });
}
function stat(slide, x, y, w, value, label, color = C.accent1) {
  tb(slide, value, { x, y, w, h: 0.8, fontSize: 40, bold: true, color, fontFace: "Cambria" });
  tb(slide, label, { x, y: y + 0.8, w, h: 0.6, fontSize: 13, color: C.text1 });
}
function bullets(slide, items, x, y, w, h, size = 16, color = C.text1) {
  slide.addText(items.map((t, i) => ({ text: t, options: { bullet: true,
    breakLine: i < items.length - 1, paraSpaceAfter: 8 } })),
    { isTextBox: true, x, y, w, h, fontSize: size, color, valign: "top", margin: 0 });
}
let section = null;
function newSlide(master, sectionTitle) {
  if (sectionTitle !== section) { pres.addSection({ title: sectionTitle }); section = sectionTitle; }
  return pres.addSlide({ masterName: master, sectionTitle });
}

// ================================================================ 1 Title
let s = newSlide("TITLE_DARK", "Introduction");
s.addText("Can a Meter Tell a Dorm from an Office at a Site It Has Never Seen?", { placeholder: "title" });
s.addText([
  { text: "Cross-site classification of building use from electricity load shapes (BDG2)", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Aashish Acharya  ·  CSC 6740 Data Mining  ·  Georgia State University  ·  Fall 2026" },
], { placeholder: "body" });
s.addNotes("Hi everyone. My project asks whether a building's hourly electricity meter can tell us what the building is used for, such as a school, an office or a dormitory, and, more importantly, whether that still works for buildings at a site the model has never seen.");

// ================================================================ 2 Question
s = newSlide("CONTENT", "Introduction");
s.addText("Why building use, and why unseen sites", { placeholder: "title" });
bullets(s, [
  "Energy benchmarking compares a building with peers of the same use, but use labels are often missing or wrong",
  "Uses follow different schedules (classes, office hours, nights in dorms), so the hourly load shape carries the label",
  "A new portfolio is a new site: different climate, equipment and labeling habits",
], 0.6, 1.5, 6.0, 3.6, 18);
card(s, 7.0, 1.5, 5.7, 3.9, C.text2, "rq-card");
tb(s, "Research question", { x: 7.35, y: 1.75, w: 5.0, h: 0.4, fontSize: 14, bold: true, color: C.accent2 });
tb(s, "How well do load-shape features classify building use at previously unseen sites, and how much does performance decline compared with random cross-validation?",
   { x: 7.35, y: 2.2, w: 5.0, h: 2.0, fontSize: 19, color: C.background1, fontFace: "Cambria", italic: true });
tb(s, "Sub-questions: which classes transfer, and which features matter?",
   { x: 7.35, y: 4.45, w: 5.0, h: 0.7, fontSize: 14, color: C.background2 });
s.addNotes("Benchmarking needs a building's primary use, but in real portfolios that label is often missing. Because uses follow different schedules, the meter data should reveal the use. Most studies test this with random splits. In practice, we would apply the model to a new portfolio, which is a new site. So my research question is how well this works at unseen sites and how much random cross-validation overstates it.");

// ================================================================ 3 Validation trap (diagram)
s = newSlide("CONTENT", "Introduction");
s.addText("Random splits let a model learn the site, not the use", { placeholder: "title" });
const siteNames = ["Site A", "Site B", "Site C"];
function drawScheme(x0, title, testPattern, caption) {
  tb(s, title, { x: x0, y: 1.45, w: 5.6, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
  siteNames.forEach((name, i) => {
    const y = 2.1 + i * 1.05;
    tb(s, name, { x: x0, y: y + 0.12, w: 1.0, h: 0.4, fontSize: 14, color: C.text1 });
    for (let j = 0; j < 8; j++) {
      const isTest = testPattern(i, j);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x0 + 1.1 + j * 0.52, y, w: 0.42, h: 0.62,
        rectRadius: 0.06, fill: { color: isTest ? HEX.accent4 : HEX.accent3 },
        line: { color: isTest ? HEX.accent4 : HEX.accent3 } });
    }
  });
  tb(s, caption, { x: x0, y: 5.35, w: 5.6, h: 1.0, fontSize: 14, color: C.text1 });
}
drawScheme(0.6, "Random 5-fold CV", (i, j) => (i * 3 + j) % 5 === 0,
  "Test buildings share a site with training buildings: site habits help the model.");
drawScheme(7.0, "Leave-one-site-out (LOSO)", (i) => i === 1,
  "A whole site is held out: the test mimics deploying to a new portfolio.");
s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 6.45, w: 0.25, h: 0.25, fill: { color: HEX.accent3 }, line: { color: HEX.accent3 } });
tb(s, "training building", { x: 0.95, y: 6.42, w: 2.2, h: 0.3, fontSize: 12, color: C.text1 });
s.addShape(pres.shapes.RECTANGLE, { x: 3.2, y: 6.45, w: 0.25, h: 0.25, fill: { color: HEX.accent4 }, line: { color: HEX.accent4 } });
tb(s, "test building", { x: 3.55, y: 6.42, w: 2.2, h: 0.3, fontSize: 12, color: C.text1 });
s.addNotes("This is the key methodological point. With a random split, every site appears in both training and test data, so a model can recognize site-specific habits, such as a campus's schedule or its labeling conventions. Leave-one-site-out holds out every building of one site, which mimics applying the model to a new portfolio. I compare both schemes with the same models and features.");

// ================================================================ 4 Data
s = newSlide("CONTENT", "Data and preprocessing");
s.addText("Data: Building Data Genome Project 2", { placeholder: "title" });
stat(s, 0.6, 1.5, 3.0, "1,636", "non-residential buildings at 19 sites (US, UK, Ireland)");
stat(s, 3.8, 1.5, 3.0, "17,544", "hourly readings per meter, 2016-2017");
stat(s, 0.6, 3.3, 3.0, "27.7 M", `building-hours of electricity, ${pct(M.raw.non_missing_share)} recorded`);
stat(s, 3.8, 3.3, 3.0, `${M.selection.buildings.toLocaleString("en-US")}`, `buildings at ${M.selection.sites} sites kept for modelling (5 classes)`, C.accent4);
const funnel = [["In metadata", 1636], ["Electricity meter", 1578], ["Use label", 1559],
  ["≥80% positive hours", 1400], ["Real hourly data", 1336], ["Class at ≥5 sites", M.selection.buildings]];
s.addChart(pres.charts.BAR, [{ name: "Buildings", labels: funnel.map((r) => r[0]), values: funnel.map((r) => r[1]) }], {
  x: 7.0, y: 1.4, w: 5.8, h: 4.2, barDir: "bar", catAxisOrientation: "maxMin",
  chartColors: [HEX.accent1], showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12,
  dataLabelColor: HEX.dk1, catAxisLabelFontSize: 12, valAxisHidden: true, showLegend: false,
  valGridLine: { style: "none" }, catGridLine: { style: "none" }, catAxisLabelColor: HEX.dk1,
  showTitle: true, title: "Selection funnel (buildings)", titleFontSize: 14, titleColor: HEX.dk2,
  catAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", barGapWidthPct: 40,
});
const cc = M.selection.class_counts;
tb(s, `Classes: Education ${cc.Education}, Office ${cc.Office}, Entertainment ${cc.Entertainment}, Lodging ${cc.Lodging}, Public services ${cc["Public services"]}`,
   { x: 0.6, y: 5.4, w: 6.2, h: 0.9, fontSize: 14, color: C.text1 });
tb(s, "Rule: a class must have ≥5 usable buildings at each of ≥5 sites, so it can be tested at unseen sites.",
   { x: 7.0, y: 5.75, w: 5.8, h: 0.8, fontSize: 13, color: "52514E", italic: true });
s.addNotes("BDG2 has two years of hourly meter data for 1,636 buildings at 19 sites. After requiring a label, at least 80 percent positive readings, real hourly data, and a class that occurs at enough sites, 1,217 buildings at 16 sites remain, in five classes. Education is the largest class.");

// ================================================================ 5 Data quality
s = newSlide("CONTENT", "Data and preprocessing");
s.addText("Data quality: one whole site has no hourly shape", { placeholder: "title" });
card(s, 0.6, 1.45, 5.2, 2.15, C.background2, "gator-card");
tb(s, "Finding", { x: 0.85, y: 1.6, w: 4.7, h: 0.4, fontSize: 15, bold: true, color: C.accent4 });
tb(s, "All 52 usable buildings at site Gator (and 2 others) repeat one value all day: daily totals spread over 24 h. Their flat profiles would let a model recognize the site, so they were excluded (1,271 → 1,217 buildings).",
   { x: 0.85, y: 2.0, w: 4.7, h: 1.5, fontSize: 14, color: C.text1 });
tb(s, "Cleaning rules (readings set to missing, not invented)", { x: 0.6, y: 3.85, w: 5.2, h: 0.4, fontSize: 15, bold: true, color: C.text2 });
s.addTable([
  [{ text: "Rule", options: { bold: true } }, { text: "Building-hours", options: { bold: true, align: "right" } }],
  ["DST transition hours", { text: "3,799", options: { align: "right" } }],
  ["Zero runs ≥ 24 h", { text: "372,525", options: { align: "right" } }],
  ["Stuck values ≥ 24 h", { text: "692,290", options: { align: "right" } }],
  ["Spikes > 10 × median", { text: "25,888", options: { align: "right" } }],
  ["Missing after cleaning", { text: "6.1%", options: { align: "right" } }],
], { x: 0.6, y: 4.3, w: 5.2, colW: [3.4, 1.8], fontSize: 13, color: HEX.dk1, rowH: 0.36,
     border: { type: "solid", pt: 0.5, color: "D9D8D3" }, fill: { color: "FFFFFF" } });
fitImage(s, "fig02_cleaning_example", 6.2, 1.45, 6.6, 5.2, "Raw and cleaned series of one building");
s.addNotes("Exploration found a site-level artefact: at site Gator every building reports the same value for all 24 hours of a day. These are daily totals, not hourly data, so I excluded them. This is the one change from my proposal: 1,217 buildings at 16 sites instead of 1,271 at 17. Other cleaning rules turn suspicious readings into missing values. The figure shows a building where months of zeros were removed.");

// ================================================================ 6 Profiles
s = newSlide("CONTENT", "Data and preprocessing");
s.addText("Exploration: each use has its own daily rhythm", { placeholder: "title" });
fitImage(s, "fig03_class_profiles", 0.5, 1.35, 8.4, 5.4, "Median weekday and weekend profiles per class");
bullets(s, [
  "Education and office: weekday daytime plateau, flat weekend",
  "Lodging (dorms): lowest at dawn, peaks in the evening, same on weekends",
  "Entertainment peaks later (17-20 h)",
  "Public services: weakest daily swing",
], 9.2, 1.6, 3.6, 4.6, 15);
s.addNotes("Each series is divided by its own mean so only the shape matters. Education and office look almost identical on weekdays, which already hints at a confusion we will see later. Dormitories have the opposite shape, peaking in the evening and similar on weekends. Bands show the spread across buildings, which is wide.");

// ================================================================ 7 Features
s = newSlide("CONTENT", "Method");
s.addText("50 scale-free load-shape features, no identifiers", { placeholder: "title" });
const feat = [
  ["24", "Weekday hourly profile", "Mean weekday load at each hour, divided by the building mean"],
  ["12", "Monthly profile", "Captures summer breaks, heating and cooling seasons"],
  ["14", "Shape statistics", "Night/day, weekend/weekday, load factor, peak hour (sin, cos), 24 h and 168 h autocorrelation, summer/winter, holiday ratio, ramps, variability"],
];
feat.forEach(([n, head, body], i) => {
  const x = 0.6 + i * 4.15;
  card(s, x, 1.5, 3.9, 3.3, C.background2, `feature-card-${i}`);
  tb(s, n, { x: x + 0.3, y: 1.7, w: 3.3, h: 0.9, fontSize: 44, bold: true, color: C.accent1, fontFace: "Cambria" });
  tb(s, head, { x: x + 0.3, y: 2.6, w: 3.3, h: 0.45, fontSize: 17, bold: true, color: C.text2 });
  tb(s, body, { x: x + 0.3, y: 3.1, w: 3.3, h: 1.6, fontSize: 13, color: C.text1 });
});
card(s, 0.6, 5.1, 12.2, 1.4, C.text2, "leakage-card");
tb(s, "Leakage control", { x: 0.9, y: 5.25, w: 3, h: 0.4, fontSize: 15, bold: true, color: C.accent2 });
tb(s, "IDs like Panther_office_Hannah contain the site and the use, so IDs, site, time zone, coordinates and other metadata are never features. Imputation and scaling are fit on training folds only.",
   { x: 0.9, y: 5.65, w: 11.6, h: 0.8, fontSize: 14, color: C.background1 });
s.addNotes("Each building becomes one row of 50 features. Because every series is divided by its mean, a big and a small office look the same. Leakage control matters here: the building IDs literally contain the word office or education, so they are never used, and neither is any site metadata.");

// ================================================================ 8 Models and evaluation
s = newSlide("CONTENT", "Method");
s.addText("Four models, two validation schemes, one metric", { placeholder: "title" });
const models = [["Majority baseline", "reference floor"], ["Logistic regression", "linear, interpretable coefficients"],
  ["Decision tree (depth 4)", "readable rules"], ["Random forest (500 trees)", "nonlinear, strong baseline"]];
models.forEach(([m, why], i) => {
  numberBadge(s, 0.6, 1.55 + i * 0.95, i + 1);
  tb(s, m, { x: 1.3, y: 1.5, w: 4.5, h: 0.4, fontSize: 17, bold: true, color: C.text2, y: 1.5 + i * 0.95 });
  tb(s, why, { x: 1.3, y: 1.9 + i * 0.95, w: 4.5, h: 0.35, fontSize: 13, color: "52514E" });
});
tb(s, "All class-weighted; hyperparameters fixed in advance (no tuning on test folds).",
   { x: 0.6, y: 5.5, w: 5.4, h: 0.8, fontSize: 13, color: "52514E", italic: true });
card(s, 6.6, 1.5, 6.2, 4.9, C.background2, "eval-card");
bullets(s, [
  "Random: stratified 5-fold CV, repeated 5 times",
  `LOSO: ${M.selection.sites} folds, one whole site held out each time`,
  "Primary metric: macro-F1 (all five classes count equally); also balanced accuracy",
  "95% CIs from a site-level bootstrap (2,000 resamples of whole sites), paired across schemes",
  "Interpretation: per-class and per-site results, permutation importance on held-out sites",
], 6.9, 1.8, 5.7, 4.4, 15);
s.addNotes("I compare a majority baseline, logistic regression, a shallow tree and a random forest. Hyperparameters are fixed in advance so both schemes test exactly the same models. Macro-F1 is the main metric because accuracy would reward always predicting education. Confidence intervals resample whole sites, because buildings at one site are not independent.");

// ================================================================ 9 Main result
s = newSlide("CONTENT", "Results");
s.addText("Every model loses at unseen sites", { placeholder: "title" });
const modelNames = ["Majority baseline", "Logistic regression", "Decision tree", "Random forest"];
s.addChart(pres.charts.BAR, [
  { name: "Random 5-fold CV", labels: modelNames, values: modelNames.map((m) => +f3(res(m, "Random 5-fold CV").macro_f1)) },
  { name: "Leave-one-site-out", labels: modelNames, values: modelNames.map((m) => +f3(res(m, "Leave-one-site-out").macro_f1)) },
], {
  x: 0.5, y: 1.35, w: 7.6, h: 5.3, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
  chartColors: [HEX.accent3, HEX.accent4], showValue: true, dataLabelPosition: "outEnd",
  dataLabelFormatCode: "0.00", dataLabelFontSize: 12, dataLabelColor: HEX.dk1,
  valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.2, valAxisLabelFontSize: 12,
  catAxisLabelFontSize: 12, catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.dk1,
  valGridLine: { color: "E4E3DF", size: 0.75 }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "t", legendFontSize: 12, showTitle: true, title: "Macro-F1",
  titleFontSize: 14, titleColor: HEX.dk2, valAxisLabelFormatCode: "0.0",
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
});
card(s, 8.5, 1.5, 4.3, 2.5, C.text2, "gap-card");
tb(s, `−${f2(GAP.observed)}`, { x: 8.8, y: 1.65, w: 3.8, h: 0.9, fontSize: 44, bold: true, color: C.accent2, fontFace: "Cambria" });
tb(s, `Random-forest macro-F1 drop (${f2(RF_R.macro_f1)} → ${f2(RF_L.macro_f1)}); 95% site-bootstrap CI ${f2(GAP.ci[0])} to ${f2(GAP.ci[1])}`,
   { x: 8.8, y: 2.55, w: 3.8, h: 1.3, fontSize: 14, color: C.background1 });
bullets(s, [
  `Logistic regression transfers best: ${f2(LR_R.macro_f1)} → ${f2(LR_L.macro_f1)}`,
  "The model ranking flips: the best model under random CV is not the best at new sites",
  `All models stay well above the baseline (${f2(res("Majority baseline", "Leave-one-site-out").macro_f1)})`,
], 8.5, 4.3, 4.3, 2.4, 14);
s.addNotes(`This is the main result. Under random cross-validation the random forest reaches a macro-F1 of ${f2(RF_R.macro_f1)}. At unseen sites it drops to ${f2(RF_L.macro_f1)}, a gap of ${f2(GAP.observed)}, and the paired bootstrap interval excludes zero. Logistic regression drops less and becomes the best model at new sites, so random CV would have picked the wrong model. Everything is still far above the majority baseline, so the load shape does carry real, transferable information.`);

// ================================================================ 10 Classes
s = newSlide("CONTENT", "Results");
s.addText("Dorms and schools transfer; public services fail", { placeholder: "title" });
fitImage(s, "fig07_confusion_rf", 0.4, 1.3, 8.3, 4.4, "Random forest confusion matrices, random CV and LOSO");
const ps = M.public_services_dominant_site;
card(s, 9.0, 1.45, 3.8, 2.4, C.background2, "ps-card");
tb(s, `${pct(ps.recall_random)} → ${pct(ps.recall_loso)}`, { x: 9.25, y: 1.6, w: 3.4, h: 0.8, fontSize: 36, bold: true, color: C.accent4, fontFace: "Cambria" });
tb(s, `Public-services recall at ${ps.site} (${ps.buildings} buildings, 67% of the class) when ${ps.site} is held out`,
   { x: 9.25, y: 2.4, w: 3.4, h: 1.3, fontSize: 13, color: C.text1 });
bullets(s, [
  "Lodging and education keep most of their recall",
  "61% of offices at new sites are called education: campus offices run on the teaching schedule",
], 9.0, 4.15, 3.8, 2.5, 14);
tb(s, "Rows: true class; values: share of the row (counts in brackets).", { x: 0.6, y: 5.85, w: 8.0, h: 0.4, fontSize: 12, color: "52514E", italic: true });
s.addNotes("Breaking the result down by class: lodging and education transfer well. Offices are mostly confused with education, which makes sense on university campuses. Public services fail completely at unseen sites. Two thirds of that class sits at one site, Rat. When Rat is held out, the model has only 41 public-services buildings from other sites, with very different functions, and it never recognizes Rat's.");

// ================================================================ 11 Sites
s = newSlide("CONTENT", "Results");
s.addText("Some sites are much harder, and features reveal the site", { placeholder: "title" });
fitImage(s, "fig09_per_site_accuracy", 0.5, 1.3, 6.3, 5.4, "Per-site accuracy under LOSO and random CV");
const si = M.site_identifiability;
card(s, 7.2, 1.5, 5.6, 2.3, C.text2, "site-id-card");
tb(s, `${pct(si.balanced_accuracy)} vs ${pct(si.chance)}`, { x: 7.5, y: 1.65, w: 5.0, h: 0.8, fontSize: 38, bold: true, color: C.accent2, fontFace: "Cambria" });
tb(s, `Balanced accuracy of predicting the SITE from the same 50 features, vs. chance (${si.sites} sites)`,
   { x: 7.5, y: 2.5, w: 5.0, h: 1.1, fontSize: 14, color: C.background1 });
bullets(s, [
  "Load shape carries a strong site signature: the shortcut random CV can exploit",
  "Eagle and Rat lose the most when held out; education-heavy sites barely change",
], 7.2, 4.1, 5.6, 2.5, 15);
s.addNotes("Per site, the drop is very uneven. Eagle and Rat are much harder when unseen, while sites dominated by education are about as easy as before. A random forest can predict which site a building belongs to far better than chance from the same features. That is exactly the shortcut random cross-validation rewards.");

// ================================================================ 12 Importance
s = newSlide("CONTENT", "Results");
s.addText("What transfers: the weekday hourly profile", { placeholder: "title" });
fitImage(s, "fig10_permutation_importance", 0.5, 1.3, 8.6, 4.4, "Permutation importance on held-out sites");
bullets(s, [
  "Measured on held-out sites, so it shows what transfers",
  "Shuffling the 24 hourly values together costs the most macro-F1",
  "Single features matter little alone: they are strongly correlated",
  "Tree's first split: weekend-to-weekday ratio ≤ 0.95",
], 9.4, 1.5, 3.4, 4.9, 14);
s.addNotes("Permutation importance is computed on held-out sites with the models that never saw them. Shuffling the 24-hour weekday profile as a group causes by far the largest drop. Individual features look small because they are correlated, which is why I also shuffled groups. The decision tree's first split, weekend versus weekday, separates working-week buildings from dorms and entertainment.");

// ================================================================ 13 Clustering + robustness
s = newSlide("CONTENT", "Results");
s.addText("Clustering and robustness checks", { placeholder: "title" });
fitImage(s, "fig12_clustering", 0.5, 1.3, 7.6, 2.8, "k-means clustering of weekday profiles");
const cl = M.clustering;
tb(s, `k-means finds few natural shapes (best silhouette at k = ${cl.k_best_silhouette}); with k = 5 clusters agree weakly with labels (ARI ${f2(cl.ari_vs_use)}). One cluster holds most dorms.`,
   { x: 0.6, y: 4.3, w: 7.4, h: 0.9, fontSize: 14, color: C.text1 });
const sens = M.sensitivity_coverage;
s.addTable([
  [{ text: "Coverage rule", options: { bold: true } }, { text: "Bldgs", options: { bold: true, align: "right" } },
   { text: "Random", options: { bold: true, align: "right" } }, { text: "LOSO", options: { bold: true, align: "right" } },
   { text: "Gap", options: { bold: true, align: "right" } }],
  ...sens.map((r) => [`≥ ${pct(r.min_coverage)} positive hours`, { text: String(r.buildings), options: { align: "right" } },
    { text: f2(r.random_cv_macro_f1), options: { align: "right" } }, { text: f2(r.loso_macro_f1), options: { align: "right" } },
    { text: f2(r.gap), options: { align: "right" } }]),
], { x: 0.6, y: 5.3, w: 7.4, colW: [3.0, 1.0, 1.1, 1.1, 1.2], fontSize: 13, color: HEX.dk1, rowH: 0.33,
     border: { type: "solid", pt: 0.5, color: "D9D8D3" } });
fitImage(s, "fig14_site_count_curve", 8.4, 1.3, 4.4, 3.2, "Macro-F1 at unseen sites vs number of training sites");
const std = M.site_standardisation;
bullets(s, [
  "More training sites help, but stay far below random CV",
  `Site-wise standardisation did not help (LOSO ${f2(std["original features"].loso_macro_f1)} → ${f2(std["site-standardised features"].loso_macro_f1)})`,
], 8.4, 4.75, 4.4, 1.9, 13);
s.addNotes("Clustering shows that natural load-shape groups are fewer than the labeled uses, which limits any shape-based classifier. The gap is stable whether I require 50, 80 or 90 percent coverage. Adding training sites helps, but the curve stays well below the random-CV level. Standardizing features within each site, a simple label-free fix, did not help.");

// ================================================================ 14 Conclusions
s = newSlide("SECTION_DARK", "Conclusion");
s.addText("Conclusions", { placeholder: "title" });
const concl = [
  ["Load shape transfers, partly", `Best macro-F1 at unseen sites ${f2(LR_L.macro_f1)}, over 3× the baseline; dorms and schools are recognized reliably`],
  ["Random CV overstates performance", `Random forest: ${f2(RF_R.macro_f1)} → ${f2(RF_L.macro_f1)}; the ranking of models even flips`],
  ["Why", "Features reveal the site, labels differ by site (public services, campus offices), and shapes are fewer than labels"],
  ["Practice", "Report site-held-out results; do not infer office vs. education or public services from electricity alone"],
];
concl.forEach(([h, b], i) => {
  const y = 1.45 + i * 1.12;
  numberBadge(s, 0.7, y + 0.05, i + 1, C.accent2);
  tb(s, h, { x: 1.45, y, w: 11, h: 0.42, fontSize: 19, bold: true, color: C.background1 });
  tb(s, b, { x: 1.45, y: y + 0.45, w: 11, h: 0.55, fontSize: 15, color: C.background2 });
});
tb(s, "Limitations: 16 sites (Rat holds 20%), fixed hyperparameters, electricity only, labels taken as given.  Next: domain adaptation, weather-normalized features, hierarchical labels.",
   { x: 0.7, y: 6.0, w: 12.0, h: 0.75, fontSize: 13, color: "B8C9C7", italic: true });
s.addNotes("To conclude: load shapes do carry transferable information about building use, especially for dormitories and schools. But random cross-validation overstates performance substantially and even picks the wrong model. The causes are site signatures, inconsistent labels, and the fact that natural load shapes are fewer than labeled uses. Anyone deploying this should report site-held-out results.");

// ================================================================ 15 Thanks
s = newSlide("TITLE_DARK", "Conclusion");
s.addText("Thank you. Questions?", { placeholder: "title" });
s.addText([
  { text: "Code, figures and tables: github.com/<your-user>/bdg2-building-use", options: { breakLine: true } },
  { text: "Data: Miller et al., The Building Data Genome Project 2, Scientific Data 7:368 (2020)", options: { breakLine: true } },
  { text: "AI use: Claude (Anthropic) assisted with code drafting, debugging and editing; all results come from running the code on the official data.", options: { fontSize: 14 } },
], { placeholder: "body" });
s.addNotes("Thank you. The code, every figure and table, and a Colab notebook are in the repository. I'm happy to take questions.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (APPLY_THEME) {
    const { applyTheme } = require(APPLY_THEME);
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})();
