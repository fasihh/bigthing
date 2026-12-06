// FYP-I presentation: plain default Office look (white background, black Calibri text).
const path = require('path');
const pptxgen = require('pptxgenjs');
const { applyTheme } = require('/root/.claude/skills/synced/1aa1b7eb-5cb9-4d43-94a8-82aee271b6a0_4f7171ba-eb3e-4ff6-909e-3c646cb3bb16/pptx/scripts/apply_theme.js');

const A = (f) => path.join(__dirname, '..', 'report', 'assets', f);
const THEME = {
  name: 'Office Theme', headFontFace: 'Calibri', bodyFontFace: 'Calibri',
  colors: { dk1: '000000', lt1: 'FFFFFF', dk2: '44546A', lt2: 'E7E6E6', accent1: '4472C4', accent2: 'ED7D31',
    accent3: 'A5A5A5', accent4: 'FFC000', accent5: '5B9BD5', accent6: '70AD47', hlink: '0563C1', folHlink: '954F72' },
};

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE'; // 13.333 x 7.5 in, the default PowerPoint slide size
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = 'Multimodal Fusion via Variational JEPA - FYP-I';
const C = pres.SchemeColor;
const NUM = { x: 11.9, y: 6.95, w: 1.0, h: 0.35, fontSize: 12, color: C.text1, align: 'right' };

// Layouts modelled on PowerPoint's default "Title Slide", "Title and Content" and "Title Only"
pres.defineSlideMaster({ title: 'Title Slide', background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 1.67, y: 1.4, w: 10.0, h: 2.2, fontSize: 44, bold: false,
      align: 'center', valign: 'bottom', color: C.text1 }, text: '' } },
    { placeholder: { options: { name: 'body', type: 'body', x: 1.67, y: 3.85, w: 10.0, h: 3.0, fontSize: 20,
      align: 'center', valign: 'top', color: C.text1 }, text: '' } },
  ] });
pres.defineSlideMaster({ title: 'Title and Content', background: { color: C.background1 }, slideNumber: NUM,
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.92, y: 0.4, w: 11.5, h: 1.2, fontSize: 40,
      valign: 'middle', color: C.text1 }, text: '' } },
    { placeholder: { options: { name: 'body', type: 'body', x: 0.92, y: 1.8, w: 11.5, h: 4.9, fontSize: 22,
      valign: 'top', color: C.text1 }, text: '' } },
  ] });
pres.defineSlideMaster({ title: 'Title Only', background: { color: C.background1 }, slideNumber: NUM,
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.92, y: 0.4, w: 11.5, h: 1.2, fontSize: 40,
      valign: 'middle', color: C.text1 }, text: '' } },
  ] });

// helpers
const bullets = (items, size = 22) => items.map((t, i) => {
  const sub = typeof t === 'object';
  return { text: sub ? t.sub : t, options: { bullet: sub ? { indent: 22 } : true, indentLevel: sub ? 1 : 0,
    fontSize: sub ? size - 4 : size, paraSpaceAfter: 8, breakLine: i < items.length - 1 } };
});
function contentSlide(title, items, notes, size = 26) {
  const s = pres.addSlide({ masterName: 'Title and Content' });
  s.addText(title, { placeholder: 'title' });
  s.addText(bullets(items, size), { placeholder: 'body' });
  s.addNotes(notes);
  return s;
}
function titleOnly(title, notes) {
  const s = pres.addSlide({ masterName: 'Title Only' });
  s.addText(title, { placeholder: 'title' });
  s.addNotes(notes);
  return s;
}
const head = (cells) => cells.map((t) => ({ text: t, options: { bold: true, fill: { color: 'F2F2F2' } } }));
function table(s, rows, x, y, w, colW, opts = {}) {
  s.addTable(rows, { x, y, w, colW, fontSize: opts.fontSize || 20, color: C.text1, fontFace: 'Calibri',
    border: { type: 'solid', pt: 0.75, color: 'BFBFBF' }, align: 'center', valign: 'middle', rowH: opts.rowH || 0.6,
    objectName: opts.name || 'results table' });
}
function image(s, file, x, y, w, pxW, pxH, alt) {
  s.addImage({ path: A(file), x, y, w, h: w * pxH / pxW, altText: alt, objectName: alt });
}
function textBox(s, items, x, y, w, h, size = 18) {
  s.addText(bullets(items, size), { x, y, w, h, valign: 'top', color: C.text1, isTextBox: true, objectName: 'notes text' });
}

// 1. Title
{
  const s = pres.addSlide({ masterName: 'Title Slide' });
  s.addText('Multimodal Fusion via Variational Joint-Embedding Predictive Architecture', { placeholder: 'title' });
  s.addText([
    { text: 'FYP-I Presentation', options: { breakLine: true } },
    { text: 'Fasih Hasan Khan (23K-0018)', options: { breakLine: true } },
    { text: 'Abdul Ahad Munaf (23K-0590)', options: { breakLine: true } },
    { text: 'Owais Rafiq (23K-2042)', options: { breakLine: true } },
    { text: 'Supervisor: Dr. Kamran Ali   |   Co-supervisor: Sania Urooj', options: { breakLine: true } },
    { text: 'Department of Artificial Intelligence, FAST-NUCES Karachi' },
  ], { placeholder: 'body' });
  s.addNotes('Introduce the team and the project title. One sentence: we test whether a multimodal model knows when it is unsure, when inputs are missing or broken.');
}

// 2. Problem
contentSlide('The Problem', [
  'Multimodal systems combine inputs such as text, voice and face',
  'In real use, an input can be missing (microphone off) or corrupted (noise, wrong clip)',
  'A reliable system should keep predicting well and say that it is less sure',
  'Most work measures accuracy on clean data only',
  'Our focus: does the model\'s uncertainty rise when its inputs get worse?',
], 'Motivate with a concrete example: a video where the transcript belongs to another clip. A good model should become less confident, not stay confidently wrong.');

// 3. Objectives
contentSlide('Objectives (from the Proposal)', [
  'Build a fusion pipeline from variational JEPA-style experts, combined mainly with Product of Experts (PoE)',
  'Evaluate it with complete and missing inputs: accuracy, probabilistic scoring, calibration and failure detection',
  'Compare the JEPA objective with reconstruction and alignment objectives',
  'Use Mixture of Experts (MoE) and attention as comparison fusion methods',
], 'These four aims structure the rest of the talk. Each results slide answers one of them.');

// 4. Background
contentSlide('Background', [
  'Base paper: Variational JEPA (Huang, 2026)',
  { sub: 'Predicts a Gaussian distribution over a hidden summary, so every prediction carries its own uncertainty' },
  'JEPA (LeCun 2022; I-JEPA 2023)',
  { sub: 'Learns by predicting summaries of hidden parts instead of rebuilding raw data' },
  'Product of Experts (Hinton 2002)',
  { sub: 'Multiplies Gaussian beliefs: confidences add up; a missing expert is simply left out' },
  'Baselines and tools: MVAE (reconstruction), InfoNCE (alignment), MoNIG (evidential), conformal calibration',
], 'Keep this short: what each idea is and why we use it. The base paper gives us probabilistic experts; PoE gives us the fusion rule.', 24);

// 5. System
{
  const s = titleOnly('Proposed System', 'Walk left to right: preprocessing, one expert per input, each outputs a mean and a spread, PoE fuses the available ones, the head predicts a score with its uncertainty. Stage 1 is self-supervised; stage 2 uses labels. Missing inputs are reported through availability flags.');
  image(s, 'system.png', 1.0, 1.75, 11.3, 1794, 842, 'System diagram: inputs, preprocessing, experts, beliefs, fusion, prediction head');
}

// 6. Datasets and evaluation
{
  const s = titleOnly('Datasets and Evaluation', 'MOSEI is the main dataset; COCO checks that the findings hold on a different task where every input matters. Explain tracking ratio in one line: 1.0 means the uncertainty grows exactly as much as the error.');
  textBox(s, [
    'CMU-MOSEI: 22,856 video clips, text + audio + video, sentiment from -3 to +3',
    'MS-COCO 2017: 27,500 images, image + two human captions, predict the number of objects',
    'Test conditions: complete, missing inputs (7 groups), noisy input, swapped input',
    '3 seeds per setting; frozen, fine-tuned and supervised experts',
  ], 0.92, 1.8, 6.2, 4.8, 20);
  table(s, [
    head(['Metric', 'Meaning']),
    ['MAE', 'Average error'],
    ['NLL', 'Accuracy and honest uncertainty together'],
    ['Cov90', 'Share of answers inside the 90% range (target 0.90)'],
    ['Tracking ratio', 'Rise in uncertainty / rise in error (ideal 1.0)'],
    ['AUROC', 'Detecting broken inputs (0.5 = guessing)'],
  ], 7.4, 1.8, 5.0, [1.7, 3.3], { fontSize: 16, rowH: 0.78, name: 'metrics table' });
}

// 7. Fusion comparison
{
  const s = titleOnly('Result 1: Fusion Comparison', 'On MOSEI, PoE and attention beat MoE clearly because MoE gives weak audio and video the same weight as text. On COCO every input matters, so the rules are close; with frozen experts attention and MoE are slightly ahead. Coverage is near 0.90 for all rules.');
  table(s, [
    head(['Setting', 'PoE', 'MoE', 'Attention']),
    ['MOSEI, frozen', '0.727', '0.756', '-'],
    ['MOSEI, fine-tuned', '0.563', '0.641', '0.564'],
    ['MOSEI, supervised', '0.558', '0.637', '-'],
    ['COCO, frozen', '0.666', '0.645', '0.639'],
    ['COCO, fine-tuned', '0.488', '-', '-'],
  ], 0.92, 1.8, 7.4, [2.9, 1.5, 1.5, 1.5]);
  s.addText('Error (MAE), lower is better. "-": not tested in that setting.', { x: 0.92, y: 5.55, w: 7.4, h: 0.4, fontSize: 12, color: C.text1, isTextBox: true });
  textBox(s, [
    'PoE is the most accurate on MOSEI, where text dominates',
    'On COCO the rules are close',
    'Average coverage is close to 0.90 for every rule',
  ], 8.7, 1.8, 3.8, 4.6, 20);
}

// 8. Pretraining
{
  const s = titleOnly('Result 2: Pretraining Objectives', 'Once experts are trained with labels, all objectives reach the same error, including no pretraining at all. Only frozen experts show a difference, and there alignment is best. Both datasets have many labels, so this may change with fewer labels.');
  table(s, [
    head(['Pretraining', 'MOSEI frozen', 'MOSEI fine-tuned', 'COCO frozen', 'COCO fine-tuned']),
    ['Variational JEPA', '0.727', '0.563', '0.709', '0.397'],
    ['Reconstruction', '0.713', '0.564', 'Not run', 'Not run'],
    ['Alignment', '0.701', '0.564', '0.603', '0.395'],
    ['None (supervised)', 'N/A', '0.558', 'N/A', '0.395'],
  ], 0.92, 1.8, 11.5, [3.1, 2.1, 2.1, 2.1, 2.1]);
  s.addText('Error (MAE), PoE fusion, all inputs. N/A: supervised experts have no frozen version.', { x: 0.92, y: 5.2, w: 11.5, h: 0.4, fontSize: 12, color: C.text1, isTextBox: true });
  textBox(s, [
    'With labels, the pretraining method makes almost no difference',
    'With frozen experts, alignment does best; variational JEPA does not beat the alternatives',
  ], 0.92, 5.65, 11.5, 1.4, 22);
}

// 9. Missing inputs
{
  const s = titleOnly('Result 3: Missing Inputs', 'This is the positive result. When the model is told an input is missing, PoE removes that expert\'s confidence and the uncertainty grows. It tracks fully on MOSEI and partly on COCO, where the image is under-weighted. Per-group calibration fixes the remaining gaps.');
  table(s, [
    head(['Input reported missing', 'Experts', 'Tracking ratio']),
    ['MOSEI: text', 'Frozen', '1.01'],
    ['MOSEI: text', 'Fine-tuned', '0.96'],
    ['COCO: one caption', 'Fine-tuned', '0.97 to 0.99'],
    ['COCO: the image', 'Fine-tuned', '0.78'],
  ], 0.92, 1.8, 6.8, [2.9, 1.8, 2.1]);
  textBox(s, [
    'Uncertainty rises with the error when an input is reported missing',
    'Calibration per input group fixes the remaining gaps',
    { sub: 'MOSEI: worst coverage gap 0.056 to 0.028' },
    { sub: 'COCO: every group 0.885 to 0.90' },
  ], 8.1, 1.8, 4.4, 4.8, 20);
}

// 10. Corrupted inputs
{
  const s = titleOnly('Result 4: Noisy and Swapped Inputs', 'This is the main open problem. A corrupted input still has its flag set to present, so the fusion has no way to know. Sigma stays flat while the error grows. The experts do disagree on swapped clips when frozen, but PoE ignores that signal and fine-tuning erases it.');
  image(s, 'noisytv_text.png', 0.6, 2.0, 7.3, 1180, 496, 'MOSEI text replaced by noise: sigma stays flat while the error grows');
  textBox(s, [
    'Noisy text: error 0.727 to 0.848, but sigma does not rise',
    'Only 79% of answers inside the 90% range',
    'Swapped input: sigma detects it no better than guessing (AUROC 0.50)',
    'Expert disagreement does detect it (up to 0.87 MOSEI, 0.91 COCO), but only for frozen experts',
  ], 8.2, 1.75, 4.6, 5.0, 18);
}

// 11. Additional experiments
{
  const s = titleOnly('Additional Experiments', 'Briefly: we reproduced the base paper exactly and then ran 10 more seeds; the main claim against reconstruction holds, but plain JEPA usually wins and VJEPA can fail badly on some seeds. Then the baselines and the first fixes for corrupted inputs.');
  image(s, 'huang_reproduction.png', 0.6, 2.0, 6.6, 1199, 472, 'Reproduction of the base paper over 15 seeds');
  textBox(s, [
    'Base paper reproduced exactly; on 10 new seeds plain JEPA beats VJEPA 7 times',
    'MoNIG: best error ranking, but least honest ranges with broken inputs (0.70 coverage)',
    'Noise input: PoE gives it 3-5% weight with JEPA experts vs 31% with reconstruction',
    'First fixes: variational target (detection 0.38 to 0.71); CXF on COCO (error 0.570 to 0.524)',
  ], 7.5, 1.75, 5.2, 5.0, 18);
}

// 12. Conclusion
contentSlide('Conclusion', [
  'Built and evaluated the proposed system on two datasets, as set out in the proposal',
  'PoE is an accurate main fusion rule, especially when one input dominates',
  'Missing inputs: uncertainty rises with the error, and calibration makes the ranges reliable',
  'Corrupted inputs: uncertainty does not react, for every fusion rule tested',
  'The disagreement between experts holds the missing signal',
  'Pretraining method matters little once experts are trained with labels',
], 'Restate the main contrast: missing inputs are handled; silently corrupted inputs are not.', 24);

// 13. FYP-II
contentSlide('Goals for FYP-II', [
  'Make the system respond to corrupted or unreliable inputs, so its uncertainty reflects input quality',
  'Explore changes to the experts, fusion or training, guided by FYP-I findings',
  'Test in a wider range of conditions and on additional data',
  'Deliver a complete, documented and reproducible system',
], 'Keep this high level, matching the report.');

// 14. Questions
{
  const s = pres.addSlide({ masterName: 'Title Slide' });
  s.addText('Thank You', { placeholder: 'title' });
  s.addText('Questions?', { placeholder: 'body' });
  s.addNotes('Open for questions.');
}

pres.writeFile({ fileName: path.join(__dirname, 'FYP-I_Presentation.pptx') })
  .then(async (f) => { await applyTheme(f, THEME); console.log('wrote', f); });
