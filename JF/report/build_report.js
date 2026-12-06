const fs = require('fs');
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType, HeadingLevel,
  WidthType, PageOrientation, BorderStyle, ShadingType, LevelFormat, PageBreak, Footer, PageNumber, TabStopType, ExternalHyperlink, InternalHyperlink, Bookmark,
} = require('docx');

const FONT = 'Arial';
const W = 9360; // content width in DXA (US Letter, 1 inch margins)
const IMG = (f) => fs.readFileSync(require('path').join(__dirname, 'assets', f));

// ---------- references, numbered in order of first citation ----------
const REF = {
  zadeh: 'A. B. Zadeh, P. P. Liang, S. Poria, E. Cambria, and L.-P. Morency, "Multimodal Language Analysis in the Wild: CMU-MOSEI Dataset and Interpretable Dynamic Fusion Graph," in Proc. ACL, 2018.',
  lecun: 'Y. LeCun, "A Path Towards Autonomous Machine Intelligence," position paper, OpenReview, 2022.',
  ijepa: 'M. Assran, Q. Duval, I. Misra, P. Bojanowski, P. Vincent, M. Rabbat, Y. LeCun, and N. Ballas, "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture," in Proc. CVPR, 2023.',
  vjepa: 'Y. Huang, "VJEPA: Variational Joint Embedding Predictive Architectures as Probabilistic World Models," arXiv preprint arXiv:2601.14354, 2026.',
  hinton: 'G. E. Hinton, "Training Products of Experts by Minimizing Contrastive Divergence," Neural Computation, 2002.',
  mvae: 'M. Wu and N. Goodman, "Multimodal Generative Models for Scalable Weakly-Supervised Learning," in Proc. NeurIPS, 2018.',
  mmvae: 'Y. Shi, N. Siddharth, B. Paige, and P. H. S. Torr, "Variational Mixture-of-Experts Autoencoders for Multi-Modal Deep Generative Models," in Proc. NeurIPS, 2019.',
  burda: 'Y. Burda, H. Edwards, D. Pathak, A. Storkey, T. Darrell, and A. A. Efros, "Large-Scale Study of Curiosity-Driven Learning," in Proc. ICLR, 2019.',
  byol: 'J.-B. Grill et al., "Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning," in Proc. NeurIPS, 2020.',
  vicreg: 'A. Bardes, J. Ponce, and Y. LeCun, "VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning," in Proc. ICLR, 2022.',
  cpc: 'A. van den Oord, Y. Li, and O. Vinyals, "Representation Learning with Contrastive Predictive Coding," arXiv preprint arXiv:1807.03748, 2018.',
  conformal: 'A. N. Angelopoulos and S. Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification," arXiv preprint arXiv:2107.07511, 2021.',
  mccf: 'A. Moayedikia, "Conformal Fusion Under Missing Modalities," arXiv preprint arXiv:2608.07183, 2026.',
  msena: 'H. Mao, Z. Yuan, H. Xu, W. Yu, Y. Liu, and K. Gao, "M-SENA: An Integrated Platform for Multimodal Sentiment Analysis," in Proc. ACL System Demonstrations, 2022.',
  bert: 'J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in Proc. NAACL, 2019.',
  covarep: 'G. Degottex, J. Kane, T. Drugman, T. Raitio, and S. Scherer, "COVAREP: A Collaborative Voice Analysis Repository for Speech Technologies," in Proc. ICASSP, 2014.',
  coco: 'T.-Y. Lin, M. Maire, S. Belongie, et al., "Microsoft COCO: Common Objects in Context," in Proc. ECCV, 2014.',
  cococap: 'X. Chen, H. Fang, T.-Y. Lin, et al., "Microsoft COCO Captions: Data Collection and Evaluation Server," arXiv preprint arXiv:1504.00325, 2015.',
  kaggle: 'COCO 2017 dataset, a Kaggle copy of the official release at cocodataset.org. https://www.kaggle.com/datasets/awsaf49/coco-2017-dataset',
  dino: 'M. Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision," arXiv preprint arXiv:2304.07193, 2023.',
  sbert: 'N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," in Proc. EMNLP, 2019.',
  gneiting: 'T. Gneiting and A. E. Raftery, "Strictly Proper Scoring Rules, Prediction, and Estimation," Journal of the American Statistical Association, vol. 102, no. 477, pp. 359-378, 2007.',
  monig: 'H. Ma, Z. Han, C. Zhang, H. Fu, and J. T. Zhou, "Trustworthy Multimodal Regression with Mixture of Normal-inverse Gamma Distributions," in Proc. NeurIPS, 2021.',
  sjepa: 'N. Giakoumoglou et al., "Stochastic Joint Embedding Predictive Architectures," arXiv preprint arXiv:2611.09302, 2026.',
  repo: 'Code, configurations and results for this project. https://github.com/fasihh/bigthing (folder JF/), 2026.',
};
const URL = {
  zadeh: 'https://aclanthology.org/P18-1208/', lecun: 'https://openreview.net/forum?id=BZ5a1r-kVsf', ijepa: 'https://arxiv.org/abs/2301.08243',
  vjepa: 'https://arxiv.org/abs/2601.14354', hinton: 'https://doi.org/10.1162/089976602760128018', mvae: 'https://arxiv.org/abs/1802.05335',
  mmvae: 'https://arxiv.org/abs/1911.03393', burda: 'https://arxiv.org/abs/1808.04355', byol: 'https://arxiv.org/abs/2006.07733',
  vicreg: 'https://arxiv.org/abs/2105.04906', cpc: 'https://arxiv.org/abs/1807.03748', conformal: 'https://arxiv.org/abs/2107.07511',
  mccf: 'https://arxiv.org/abs/2608.07183', msena: 'https://aclanthology.org/2022.acl-demo.20/', bert: 'https://arxiv.org/abs/1810.04805',
  covarep: 'https://doi.org/10.1109/ICASSP.2014.6853739', coco: 'https://arxiv.org/abs/1405.0312', cococap: 'https://arxiv.org/abs/1504.00325',
  kaggle: 'https://www.kaggle.com/datasets/awsaf49/coco-2017-dataset', dino: 'https://arxiv.org/abs/2304.07193', sbert: 'https://arxiv.org/abs/1908.10084',
  gneiting: 'https://doi.org/10.1198/016214506000001437', monig: 'https://arxiv.org/abs/2111.08456', sjepa: 'https://arxiv.org/abs/2611.09302',
  repo: 'https://github.com/fasihh/bigthing',
};
const order = [];
function cite(...keys) {
  const n = keys.map((k) => {
    if (!REF[k]) throw new Error('missing ref ' + k);
    if (!order.includes(k)) order.push(k);
    return order.indexOf(k) + 1;
  });
  return '{{cite:' + n.join(',') + '}}';
}

// ---------- text helpers ----------
// **bold** and _italic_ inline markup
function runs(text, opts = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|_\{[^}]+\}|\^\{[^}]+\}|\{\{cite:[\d,]+\}\})/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...opts }));
    const t = m[0];
    if (t.startsWith('{{cite:')) {
      const nums = t.slice(7, -2).split(',');
      out.push(new TextRun({ text: '[', font: FONT, ...opts }));
      nums.forEach((n, i) => {
        out.push(new InternalHyperlink({ anchor: 'ref_' + n, children: [new TextRun({ text: n, font: FONT, color: '1F4E79', ...opts })] }));
        if (i < nums.length - 1) out.push(new TextRun({ text: ', ', font: FONT, ...opts }));
      });
      out.push(new TextRun({ text: ']', font: FONT, ...opts }));
    } else if (t.startsWith('**')) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, ...opts }));
    else if (t.startsWith('_{')) out.push(new TextRun({ text: t.slice(2, -1), subScript: true, font: FONT, ...opts }));
    else out.push(new TextRun({ text: t.slice(2, -1), superScript: true, font: FONT, ...opts }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...opts }));
  return out;
}
const P = (text, o = {}) => new Paragraph({ children: runs(text), spacing: { after: 140, line: 276 }, alignment: o.align || AlignmentType.JUSTIFIED, ...o.p });
const H1 = (t, brk = true) => new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: brk, children: [new TextRun({ text: t, font: FONT })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: t, font: FONT })] });
const Label = (t) => new Paragraph({ children: [new TextRun({ text: t, bold: true, font: FONT })], spacing: { before: 120, after: 80 }, keepNext: true });
let listId = 0;
function bullets(items) {
  return items.map((t) => new Paragraph({ numbering: { reference: 'bul', level: 0 }, children: runs(t), spacing: { after: 60, line: 264 } }));
}
function numbered(items) {
  listId++;
  return items.map((t) => new Paragraph({ numbering: { reference: 'num', level: 0, instance: listId }, children: runs(t), spacing: { after: 60, line: 264 } }));
}
const caption = (t) => new Paragraph({ children: runs(t, { size: 19 }), alignment: AlignmentType.CENTER, spacing: { before: 60, after: 220 } });
const tableTitle = (t) => new Paragraph({ children: [new TextRun({ text: t, bold: true, font: FONT, size: 20 })], spacing: { before: 160, after: 80 }, keepNext: true });
function figure(file, wIn, pxW, pxH, cap) {
  const w = Math.round(wIn * 96), h = Math.round(w * pxH / pxW);
  return [new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 40 },
    children: [new ImageRun({ type: 'png', data: IMG(file), transformation: { width: w, height: h },
      altText: { title: cap, description: cap, name: file } })] }), caption(cap)];
}
const thin = { style: BorderStyle.SINGLE, size: 4, color: 'BFBFBF' };
const none = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
function table(header, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const mk = (txt, i, isHead, bold) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    borders: { top: thin, bottom: thin, left: none, right: none },
    shading: isHead ? { fill: 'F2F2F2', type: ShadingType.CLEAR, color: 'auto' } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: runs(String(txt), { size: 19, bold: isHead || bold }) })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER,
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => mk(h, i, true)) }),
      ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => mk(c, i, false, (opts.boldRows || []).includes(r[0]))) }))],
  });
}
const EQ_ORDER = ['vjepa','kl','poe','vicreg','infonce','monig_pred','monig_fuse','monig_loss','conformal','gnll','pretrain','align','ema','recon','fusion','mix','head','stage2','mae','tr','disagree','concat','vt'];
const EQ_SIZE = {vjepa:[1296,72],kl:[1453,162],poe:[915,134],vicreg:[1309,168],infonce:[985,160],monig_pred:[1028,122],monig_fuse:[1126,179],monig_loss:[1416,205],conformal:[1418,126],gnll:[744,117],pretrain:[1323,233],align:[1275,126],ema:[1508,113],recon:[1423,261],fusion:[1150,160],mix:[1064,261],head:[766,162],stage2:[567,160],mae:[1361,160],tr:[543,124],disagree:[1286,162],concat:[1425,73],vt:[972,162]};
const eqn = (k) => '(' + (EQ_ORDER.indexOf(k) + 1) + ')';
function eq(k, keep = false) {
  const [pw, ph] = EQ_SIZE[k]; const w = Math.round(pw / 300 * 96), h = Math.round(ph / 300 * 96);
  return new Paragraph({ tabStops: [{ type: TabStopType.CENTER, position: 4680 }, { type: TabStopType.RIGHT, position: 9360 }],
    spacing: { before: 100, after: 100 }, keepLines: true, keepNext: keep,
    children: [new TextRun({ text: '\t', font: FONT }),
      new ImageRun({ type: 'png', data: IMG('eq/' + k + '.png'), transformation: { width: w, height: h },
        altText: { title: 'Equation ' + eqn(k), description: 'Equation ' + eqn(k), name: 'eq_' + k } }),
      new TextRun({ text: '\t' + eqn(k), font: FONT })] });
}
const gap = () => new Paragraph({ children: [], spacing: { after: 60 } });
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });

// ---------- cover ----------
const C = (t, size, bold = false, after = 80) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after },
  children: [new TextRun({ text: t, size, bold, font: FONT })] });
const cover = [
  new Paragraph({ children: [], spacing: { before: 1400 } }),
  C('Multimodal Fusion via Variational', 44, true, 0),
  C('Joint-Embedding Predictive Architecture', 44, true, 360),
  C('FYP-I REPORT', 28, true, 80),
  C('Fall 2026', 26, true, 420),
  C('Fasih Hasan Khan:', 24, false, 0), C('23K-0018', 24, false, 220),
  C('Abdul Ahad Munaf:', 24, false, 0), C('23K-0590', 24, false, 220),
  C('Owais Rafiq:', 24, false, 0), C('23K-2042', 24, false, 300),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 }, children: [new ImageRun({ type: 'png', data: IMG('logo.png'),
    transformation: { width: 164, height: 137 }, altText: { title: 'FAST-NUCES logo', description: 'FAST-NUCES logo', name: 'logo' } })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: [new TextRun({ text: 'Supervisor: ', bold: true, font: FONT, size: 22 }), new TextRun({ text: 'Dr. Kamran Ali', font: FONT, size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 500 }, children: [new TextRun({ text: 'Co-supervisor: ', bold: true, font: FONT, size: 22 }), new TextRun({ text: 'Sania Urooj', font: FONT, size: 22 })] }),
  C('Department of Artificial Intelligence', 26, true, 400),
  C('FAST-National University of Computer & Emerging Sciences, Karachi', 26, true, 0),
  pageBreak(),
];

const toc = [
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: 'Table of Contents', font: FONT })] }),
  ...numbered(['Introduction', 'Background and Related Work', 'Methodology', 'Testing and Results', 'System Diagram', 'Goals For FYP-II', 'Conclusion', 'References']),
  pageBreak(),
];

// ---------- 1. Introduction ----------
const intro = [
  H1('1. Introduction', false),
  P('Multimodal machine learning systems combine several sources of information, such as the text, voice and face in a video. In practice one or more of these inputs may be unavailable or damaged when the system is used: a microphone fails, a camera is covered, or a transcript is attached to the wrong clip. A useful system should then do two things. It should keep its prediction as good as the remaining inputs allow, and it should report that it is less sure. Most multimodal work measures only the first of these, on clean test data ' + cite('zadeh') + '. This project focuses on the second.'),
  P('Joint-Embedding Predictive Architectures (JEPA) learn without labels by predicting a compressed summary of one part of the data from another part, instead of rebuilding the raw data ' + cite('lecun', 'ijepa') + '. Variational JEPA (VJEPA) ' + cite('vjepa') + ' predicts a probability distribution instead of a single point, so every prediction carries its own uncertainty. Product-of-Experts (PoE) fusion ' + cite('hinton', 'mvae') + ' combines such distributions and can simply leave out an input that is missing. These two lines of work have mostly developed separately: PoE is usually paired with reconstruction-based encoders, while JEPA-style encoders are usually paired with other kinds of fusion.'),
  P('As set out in our proposal, this project builds one system that brings them together. Each input is handled by a variational JEPA-style **expert** that outputs a Gaussian belief, and the beliefs are combined mainly with PoE. We then test the whole system with complete inputs and with inputs missing or corrupted, and measure both accuracy and how honest its uncertainty is. The aims from the proposal are:'),
  ...bullets([
    'Design and implement a multimodal fusion pipeline built from variational JEPA-style experts, fused mainly with PoE.',
    'Evaluate the system under complete and missing-modality conditions using accuracy, probabilistic scoring, calibration and failure-detection measures.',
    'Compare the predictive (JEPA) training objective with reconstruction and alignment objectives under the same fusion and test protocol.',
    'Use Mixture-of-Experts (MoE) and attention-based fusion as comparison mechanisms.',
  ]),
  P('Section 2 describes the base paper and the background work that the system builds on. Section 3 describes the system, the datasets and the tests, and Section 4 gives the results, which cover each of these aims. Section 6 sets out the goals for FYP-II.'),
];

// ---------- 2. Background and Related Work ----------
const background = [
  H1('2. Background and Related Work'),
  P('This section briefly describes the base paper and the earlier work our system builds on, and why we use each.'),

  H2('2.1 Base Paper: Variational JEPA'),
  P('VJEPA ' + cite('vjepa') + ' makes the joint-embedding predictive architecture (Section 2.2) probabilistic. A context encoder embeds the visible part of the data, and a target encoder, a slowly moving average (EMA) of the context encoder, embeds the part to be predicted. A predictor then outputs a **Gaussian distribution** over the target embedding instead of a single point. Training maximises the likelihood of the target under this distribution, with a small KL penalty towards a standard normal prior. Its variant BJEPA combines the predictor with a "prior" expert by a product of experts (Section 2.3). In its "noisy TV" experiment, a slowly changing signal is hidden among a large distractor, and the JEPA-family models keep the signal while models that rebuild the data are taken over by the distractor.'),
  P('Its training objective is', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('vjepa'),
  P('where x_{ctx} is the visible context, s_{tgt} is the target embedding, p_{θ} is the predicted Gaussian, q is the target distribution and β is a small weight.'),
  P('The KL divergence between two Gaussian beliefs with means μ_{1}, μ_{2} and spreads σ_{1}, σ_{2} over d dimensions, used here and in later equations, is', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('kl'),
  P('We build on it because it gives every expert its own uncertainty, which the proposal needs, its BJEPA form already fuses Gaussian experts with PoE, the rule we apply across modalities, and its noisy TV claim motivates our tests and our reproduction (Section 4.6.1).'),

  H2('2.2 Joint-Embedding Predictive Architectures (JEPA)'),
  P('JEPA ' + cite('lecun', 'ijepa') + ' learns without labels by hiding part of the input and predicting the **representation** of the hidden part from the visible part, using an EMA target encoder and a small predictor. Because the loss is measured between representations and not raw data, the model does not have to predict unpredictable details such as noise. Our experts are pretrained this way, which also sets up the proposal\'s comparison with reconstruction and alignment.'),

  H2('2.3 Product of Experts'),
  P('Product of Experts (PoE) ' + cite('hinton') + ' combines probability models by multiplying them. For Gaussian beliefs the result is exact: the precisions (1 / sigma squared) add up and the mean is a precision-weighted average, so confident experts count more.'),
  P('For M Gaussian experts with means μ_{m} and spreads σ_{m}, the product is', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('poe'),
  P('It is our main fusion rule because it is cheap and exact, and leaving out a missing expert automatically makes the combined uncertainty larger.'),

  H2('2.4 Multimodal VAEs: MVAE and MMVAE'),
  P('MVAE ' + cite('mvae') + ' fuses one Gaussian belief per modality with PoE plus a standard normal "prior expert", and learns by rebuilding every modality from random subsets of inputs. MMVAE ' + cite('mmvae') + ' uses a mixture (average) instead of a product. MVAE serves as our reconstruction alternative and gives us the prior expert and random-subset training, while MMVAE motivates our MoE baseline.'),

  H2('2.5 Avoiding Collapse: BYOL and VICReg'),
  P('BYOL ' + cite('byol') + ' predicts the output of an EMA "target" network, and VICReg ' + cite('vicreg') + ' adds loss terms that keep every embedding dimension varied and different dimensions uncorrelated. Both stop a model from giving the same output for every input.'),
  P('The VICReg term used in this project is', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('vicreg'),
  P('where h is a batch of d-dimensional embeddings and ε is a small constant.'),
  P('For this reason our target encoder is an EMA copy, and we add a VICReg term during pretraining.'),

  H2('2.6 Contrastive Alignment'),
  P('The InfoNCE loss from Contrastive Predictive Coding ' + cite('cpc') + ' trains a model to pick the true matching pair out of many non-matching ones.', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('infonce'),
  P('where (u_{i}, v_{i}) is a matching pair in a batch of size B, cos is the cosine similarity and τ is a temperature.'),
  P('We use it as our alignment alternative, pulling each expert towards the text summary of the same clip.', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),

  H2('2.7 Evidential Multimodal Regression: MoNIG'),
  P('In MoNIG ' + cite('monig') + ', each modality outputs a Normal-Inverse-Gamma distribution, giving a prediction plus estimates of data noise and of missing evidence. Modalities are merged by adding their evidence, and the merged uncertainty grows when their predictions disagree.'),
  P('For one modality with parameters γ, ν, α and β, the prediction and its two uncertainties (data noise and lack of evidence) are', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('monig_pred'),
  P('Two modalities are merged by adding their evidence, with an extra term in β that grows when their predictions γ_{1} and γ_{2} differ:', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('monig_fuse'),
  P('Each modality and the merged result are trained with', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('monig_loss'),
  P('where Γ is the gamma function and λ = 0.01 weights a term that penalises claiming a lot of evidence when the prediction is wrong.'),
  P('We include it as the strongest published baseline on CMU-MOSEI, and because it fuses at the level of the final score rather than inside the shared summary.'),

  H2('2.8 Conformal Prediction'),
  P('Conformal prediction ' + cite('conformal') + ' uses held-out data to scale the prediction ranges so that a chosen share of true answers (here 90%) falls inside them; it can be fitted separately for each group of available modalities ' + cite('mccf') + '.'),
  P('On n calibration cases with predictions ŷ and spreads σ_{y}, the scores, the correction and the final range for a coverage level 1 − α are', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('conformal'),
  P('It is our calibration step, and it explains why missing inputs can be corrected but undetected corruption cannot.'),

  H2('2.9 The Noisy TV Problem'),
  P('An agent rewarded for finding things it cannot predict gets stuck watching random static, because its error there never falls ' + cite('burda') + '. VJEPA claims to avoid this problem, and our noisy TV tests check whether that holds with several inputs.'),
];

// ---------- 3. Methodology ----------
const method = [
  H1('3. Methodology'),
  H2('3.1 Research Approach'),
  P('This project uses an **experimental research methodology**. The whole system is built once, and its parts are then varied one at a time so that their effect can be measured. The three factors we vary are:'),
  ...numbered([
    '**How the experts are pretrained:** variational JEPA, reconstruction, alignment, or no pretraining.',
    '**How the experts are trained with labels:** kept fixed (frozen), adjusted together with the rest of the model (fine-tuned), or trained from scratch with labels only (supervised).',
    '**How the experts are combined:** PoE, MoE or attention.',
  ]),
  P('Every result is repeated with three random seeds and reported as the mean. As the proposal anticipated, a negative or mixed result is treated as a valid outcome, because the aim is to find out how the parts behave together rather than to assume that the proposed combination is best.'),

  H2('3.2 System Architecture'),
  P('The system has two stages, shown in Figure 4 (Section 5). In stage 1 the experts are pretrained without labels. In stage 2 a fusion rule and a prediction head are trained with labels.'),
  H3('3.2.1 Per-Modality Predictive Experts'),
  P('Each input (text, audio and video for CMU-MOSEI; the image and two captions for MS-COCO) has its own expert, a small two-layer transformer. The expert reads the sequence of features for its input and outputs a **belief**: a Gaussian distribution over a 64-number summary, given by a mean and a spread (sigma) for each number. A large sigma means the expert is unsure.'),
  Label('Pretraining objectives compared:'),
  ...numbered([
    '**Variational JEPA (main):** a slowly updated copy of the text expert produces a target summary of the clip, as in BYOL ' + cite('byol') + '. Each expert sees its own input with 40% of the time steps hidden and learns to give the target a high likelihood, on its own and together with randomly chosen groups of other experts. A small penalty keeps the beliefs close to a standard prior, and a VICReg term ' + cite('vicreg') + ' stops all summaries from becoming identical.',
    '**Reconstruction:** a multimodal variational autoencoder ' + cite('mvae') + ' that learns to rebuild the average features of every input.',
    '**Alignment:** a contrastive loss ' + cite('cpc') + ' that pulls each expert\'s summary towards the text summary of the same clip and away from other clips.',
    '**None:** no pretraining; the experts are trained only with labels.',
  ]),
  P('All Gaussian beliefs are scored with the Gaussian negative log-likelihood, summed over the 64 dimensions of the summary:', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('gnll'),
  P('The variational JEPA objective of our experts is', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('pretrain'),
  P('where s is the target summary from the EMA copy of the text expert, (μ_{m}, σ_{m}) is expert m\'s belief, (μ_{S}, σ_{S}) is the PoE of a random subset S of experts (Equation ' + eqn('fusion') + '), h is the target encoder\'s output and R_{VIC} is the term in Equation ' + eqn('vicreg') + '. We use β = 0.001 and λ = 1. The alignment objective applies InfoNCE (Equation ' + eqn('infonce') + ') in both directions between each expert\'s mean and the text summary:', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('align'),
  P('After every training step, the weights θ̄ of the EMA target encoder follow the text expert\'s weights θ:', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('ema'),
  P('where t is the training step and T the total number of steps, so the target changes more and more slowly as training goes on.'),
  P('The reconstruction objective decodes a sample of the fused belief back into every input:', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('recon'),
  P('where the outer average runs over the full set of inputs, each single input and one random subset, g_{m} is a small decoder for input m, x̄_{m} is the standardised average of input m\'s features, D_{m} is its size, and β_{rec} rises from 0 to 0.1 during the first 30% of training.'),
  H3('3.2.2 Fusion Mechanisms'),
  P('The fusion rule combines the beliefs of the experts that are present.'),
  ...bullets([
    '**Product of Experts (PoE, main):** multiplies the Gaussian beliefs together with a standard prior. In practice this is a weighted average of the means, where each expert\'s weight is its precision (1 / sigma squared), so confident experts count more. With the availability flags a_{m} described below, the fused belief is given by Equation ' + eqn('fusion') + '.',
    '**Mixture of Experts (MoE):** averages the experts with equal weight ' + cite('mmvae') + '.',
    '**Attention:** learns how much weight to give each expert.',
  ]),
  Label('How the model is told that an input is missing:'),
  P('Every clip comes with an availability flag for each input: 1 if the input is present and 0 if it is missing. In PoE a missing expert\'s precision is multiplied by its flag of 0, so it adds nothing to the total. With fewer experts in the total, the fused spread is larger, and the prediction head turns this into a wider prediction range. A corrupted input, in contrast, keeps its flag of 1, so the fusion rule has no direct way of knowing that anything is wrong. This difference turns out to be central to our results.', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('fusion'),
  P('Here the 1 is the standard prior, and the formulas apply to each of the 64 dimensions separately.'),
  P('MoE and attention instead form a mixture of the available experts, summarised by its mean and variance:', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('mix'),
  P('where ℓ_{m} is an attention score computed from the experts\' beliefs.'),
  H3('3.2.3 Prediction Head and Calibration'),
  P('A linear head turns the fused belief into a prediction (a sentiment score for MOSEI, an object count for COCO) together with its own uncertainty. The prediction and its variance are given by Equation ' + eqn('head') + ', and the head is trained with the Gaussian negative log-likelihood of Equation ' + eqn('stage2') + '. During training each clip is shown with a random non-empty set of inputs, with the flags set to match, so the head learns how much wider its range should be for each combination of missing inputs.', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('head', true),
  eq('stage2'),
  P('where w and b are the head\'s weights, P_{k} is the fused precision of dimension k, and α and s are learned scale and noise terms.'),
  P('After training we also test a **calibration** step, conformal prediction ' + cite('conformal') + ', which uses held-back validation data to widen or narrow the prediction ranges so that they contain the true answer at the chosen rate. Following recent work on missing modalities ' + cite('mccf') + ', we fit a separate correction for each group of available inputs.'),

  H2('3.3 Data Collection'),
  Label('Datasets Used:'),
  ...numbered([
    '**CMU-MOSEI** ' + cite('zadeh') + ' (MMSA release ' + cite('msena') + '): video clips of people giving opinions, each with text, audio and video and a sentiment score from -3 (very negative) to +3 (very positive). 16,326 clips for training, 1,871 for validation and 4,659 for testing. Text uses BERT ' + cite('bert') + ' word features, audio uses 74 COVAREP ' + cite('covarep') + ' features per frame, and video uses 35 FACET facial features per frame.',
    '**MS-COCO** ' + cite('coco') + ': the official COCO 2017 release with its images, instance annotations and human-written captions ' + cite('cococap') + ', accessed through a Kaggle copy ' + cite('kaggle') + '. Each image gives three inputs: the image (DINOv2 features ' + cite('dino') + ') and two captions written by different people (MiniLM sentence-transformer features ' + cite('sbert') + '). The task, which we built from COCO\'s own instance annotations, is to predict how many objects are in the image. 20,000 train2017 images are used for training, 2,500 for validation and all 5,000 val2017 images for testing.',
  ]),
  P('The proposal named OASIS as the second dataset. In this phase we used MS-COCO in its place. It lets us test the same claims on a second, very different task: in MOSEI the text dominates the prediction, while in COCO every input carries real information about the answer.'),
  Label('Data Preparation:'),
  P('All statistics used below (means, spreads and PCA directions) are computed on the training split only and then applied unchanged to validation and test data. The steps are also shown in Figure 4.'),
  ...bullets([
    '**MOSEI audio and video:** missing values (NaN or infinity) are set to 0, each clip is average-pooled to at most 50 time steps with a mask marking padding, and every feature is standardised to mean 0 and spread 1 and then clipped to plus or minus 10 to limit outliers.',
    '**MOSEI text:** the 768-number BERT features of each word are reduced to 128 numbers with PCA (keeping 67% of the variance) and rescaled. Sentiment labels are used as given, with the official splits.',
    '**COCO images:** resized to 256 pixels, centre-cropped to 224, colour-normalised as standard for ImageNet models, and passed through DINOv2; the patch outputs are pooled to a 7 by 7 grid plus one summary token (50 tokens).',
    '**COCO captions:** two captions per image from different annotators, each cut or padded to 32 tokens and encoded with MiniLM. All COCO inputs are then reduced to 128 numbers per token with PCA (keeping 76% to 82% of the variance).',
    '**COCO target:** the number of annotated objects (crowd annotations excluded), transformed as log2(1 + count) so that a few very crowded images do not dominate, and then standardised.',
    '**Test conditions:** missing inputs and corruptions are generated with fixed random seeds, so every model is tested on exactly the same inputs.',
  ]),

  H2('3.4 Evaluation Metrics'),
  P('The proposal asked for accuracy, probabilistic scoring, calibration and failure detection to be measured together. We use:'),
  ...numbered([
    '**MAE:** the average size of the error. Lower is better.',
    '**NLL (negative log-likelihood):** a proper scoring rule ' + cite('gneiting') + ' that rewards accurate predictions and honest uncertainty together, and punishes being confidently wrong. Lower is better.',
    '**Coverage (Cov90):** the share of test cases whose true answer falls inside the 90% prediction range. It should be 0.90; below means overconfident, above means overcautious.',
    '**Tracking ratio:** how much the uncertainty grows divided by how much the error grows when inputs are removed or damaged. 1.0 is ideal; below 1 means the model has become overconfident.',
    '**Detection AUROC:** how well a score separates damaged cases from clean ones. 0.5 is guessing and 1.0 is perfect.',
    '**Risk-coverage:** the error when only the most confident predictions are kept, which shows whether the uncertainty points to likely mistakes.',
  ]),
  P('MAE, coverage and the tracking ratio are computed as', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('mae', true),
  eq('tr'),
  P('where 1.645σ gives the 90% range of a Gaussian, the bars denote averages over the test cases, "clean" is the condition with all inputs present and clean, and "test" is the condition being studied. NLL is Equation ' + eqn('gnll') + ' averaged over the test cases.'),
];

// ---------- 3. Results ----------
const results = [
  H1('4. Testing and Results'),
  H2('4.1 Experimental Setup'),
  P('Each configuration (pretraining objective, training setting and fusion rule) is trained with three seeds and tested under the following conditions:'),
  ...numbered([
    '**Complete inputs:** all inputs present and clean.',
    '**Missing inputs:** each of the seven possible groups of inputs, with the rest reported as missing.',
    '**Noisy input:** one input mixed with random noise, up to pure noise, while still reported as present.',
    '**Swapped input:** one or more inputs taken from a different clip or image, while still reported as present.',
  ]),
  P('Pretraining runs for 30 epochs and label training for up to 40 epochs with early stopping on the validation set. All experiments were run on Kaggle; the code and results are publicly available ' + cite('repo') + '.'),

  H2('4.2 Fusion Mechanism Comparison'),
  P('Table 1 compares the fusion rules on CMU-MOSEI. MAE is measured with all inputs; NLL and coverage are averaged over the seven input groups.'),
  tableTitle('Table 1: Fusion rules on CMU-MOSEI (V-JEPA experts unless stated)'),
  table(['Setting', 'Fusion', 'MAE (all inputs)', 'NLL', 'Cov90 (target 0.90)'], [
    ['Frozen', 'PoE', '0.727', '1.420', '0.892'],
    ['Frozen', 'MoE', '0.756', '1.441', '0.889'],
    ['Fine-tuned', 'PoE', '**0.563**', '1.261', '0.883'],
    ['Fine-tuned', 'MoE', '0.641', '1.311', '0.881'],
    ['Fine-tuned', 'Attention', '0.564', '1.264', '0.874'],
    ['Supervised', 'PoE', '**0.558**', '1.258', '0.872'],
    ['Supervised', 'MoE', '0.637', '1.314', '0.882'],
  ], [1900, 1500, 2000, 1700, 2260]),
  gap(),
  P('Table 2 repeats the comparison on MS-COCO. Here all measures are averaged over the seven input groups.'),
  tableTitle('Table 2: Fusion rules on MS-COCO (averaged over all input groups)'),
  table(['Setting', 'Fusion', 'MAE', 'NLL', 'Cov90 (target 0.90)'], [
    ['Frozen', 'PoE', '0.666', '1.217', '0.905'],
    ['Frozen', 'MoE', '0.645', '1.190', '0.905'],
    ['Frozen', 'Attention', '0.639', '1.186', '0.902'],
    ['Fine-tuned', 'PoE', '**0.488**', '0.959', '0.898'],
    ['Supervised', 'PoE', '0.490', '0.954', '0.900'],
  ], [1900, 1500, 2000, 1700, 2260]),
  gap(),
  P('On MOSEI, **PoE and attention are clearly more accurate than MoE** in every setting (0.563 against 0.641 with fine-tuned experts). MoE gives the weak audio and video experts the same weight as the strong text expert, which pulls the prediction away from the text; PoE lets the most confident expert lead. On COCO, where every input is informative, the rules are much closer: with frozen experts attention and MoE are slightly ahead of PoE, and once the experts are trained with labels PoE reaches a much lower error (0.488). On COCO, MoE and attention were tested with frozen experts only. Coverage is close to 0.90 for every rule on both datasets, so **on average the uncertainty is well calibrated**. PoE is therefore a sound main choice, and its advantage is largest when one input matters much more than the others.'),

  H2('4.3 Pretraining Objective Comparison'),
  P('Table 3 compares the pretraining objectives, using PoE fusion and all inputs.'),
  tableTitle('Table 3: Error (MAE) by pretraining objective, PoE, all inputs'),
  table(['Pretraining', 'MOSEI frozen', 'MOSEI fine-tuned', 'COCO frozen', 'COCO fine-tuned'], [
    ['Variational JEPA', '0.727', '0.563', '0.709', '0.397'],
    ['Reconstruction', '0.713', '0.564', 'Not run', 'Not run'],
    ['Alignment', '**0.701**', '0.564', '**0.603**', '0.395'],
    ['None (supervised)', 'N/A', '**0.558**', 'N/A', '0.395'],
  ], [2160, 1800, 1800, 1800, 1800]),
  P('N/A: experts trained only with labels are not pretrained, so they have no frozen version. Not run: reconstruction pretraining was not tested on MS-COCO.', { p: { spacing: { before: 60, after: 140 } } }),
  gap(),
  P('The result is the same on both datasets. **Once the experts are trained with labels, the pretraining method makes almost no difference** (about 0.56 on MOSEI and 0.40 on COCO, including experts trained from scratch). The method only matters when the experts are kept frozen, and there alignment does best and variational JEPA does not beat the alternatives. Both datasets have many labelled examples and the pretraining used the same data, so with fewer labels or a larger unlabelled pretraining set the picture may change.'),

  H2('4.4 Uncertainty with Missing Modalities'),
  P('The central question of the proposal is whether the uncertainty rises when information is lost. Table 4 shows the tracking ratio when the most informative input is reported as missing (text for MOSEI, the image for COCO), and Figure 1 shows it for MOSEI across fusion rules.'),
  tableTitle('Table 4: Does the uncertainty keep up with the error when an input is missing? (PoE)'),
  table(['Input reported missing', 'Setting', 'Tracking ratio (ideal 1.0)', 'Cov90 (target 0.90)'], [
    ['MOSEI: text', 'Frozen', '**1.01**', '0.88'],
    ['MOSEI: text', 'Fine-tuned', '0.96', '0.86'],
    ['COCO: one caption', 'Fine-tuned', '0.97 to 0.99', '0.92'],
    ['COCO: the image', 'Fine-tuned', '0.78', '0.87'],
  ], [2700, 1800, 2600, 2260]),
  ...figure('tracking.png', 6.0, 1264, 438, 'Figure 1: Tracking ratio on MOSEI (1.0 means the uncertainty rises exactly as much as the error). Left: text reported missing. Right: text replaced by noise but still reported as present.'),
  P('On MOSEI, when the text is reported missing **the uncertainty rises as much as the error does** (tracking ratio 1.01 with frozen experts and 0.96 fine-tuned). PoE gets this for free: removing the text expert also removes its confidence from the total. On COCO the uncertainty also rises in the right direction, and it tracks well when a caption is missing. When the image is missing it rises by less than the error (0.78): the error grows by about 43% but sigma by only about 12%. This happens because each expert\'s sigma describes how unsure it is about its own summary, not how much it contributes to the final answer, so removing the image expert removes less confidence than the information it actually carried.'),
  Label('Calibration per input group:'),
  P('Calibration fixes the remaining gaps. On MOSEI, conformal calibration brings the missing-text case from 0.86 to 0.89, and fitting a separate correction for each group of available inputs halves the worst coverage error across groups, from 0.056 to 0.028. On COCO it brings every missing-input group to between 0.885 and 0.90. **For missing inputs, the system can therefore be made reliable on both datasets.**'),

  H2('4.5 Uncertainty with Noisy and Swapped Modalities'),
  P('The proposal also asked whether the uncertainty identifies likely wrong predictions under noisy or corrupted inputs. Here the result is negative. When the MOSEI text is gradually replaced by noise but still reported as present, the error rises from 0.727 to 0.848 while the text expert\'s sigma does not rise at all; it even falls slightly, from 0.068 to 0.061 (Figure 2). The tracking ratio falls to 0.86 for frozen experts and 0.63 for fine-tuned ones, and only 79% of the true answers fall inside the 90% ranges. The same happens for every fusion rule: sigma stays the same (a factor of 0.96 to 1.00) while the error grows by a factor of 1.09 to 1.17.'),
  ...figure('noisytv_text.png', 6.0, 1180, 496, 'Figure 2: MOSEI text gradually replaced by noise (PoE). Left: the text expert\'s sigma. Right: the error. The error grows while sigma stays flat.'),
  P('Table 5 shows whether a damaged input can be detected, either from the model\'s own sigma or from how much the experts disagree with each other. Disagreement is measured, for every pair of experts, as the difference between their two beliefs (a symmetric KL divergence), averaged over the pairs. On a normal clip the experts describe the same moment and roughly agree; on a swapped clip they do not.', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('disagree'),
  P('where the mean is taken over every pair of available experts i and j, and k runs over the 64 dimensions.'),
  tableTitle('Table 5: Detecting a swapped input (AUROC, 0.5 = guessing)'),
  table(['Dataset', 'Experts', 'Using sigma', 'Using disagreement'], [
    ['MOSEI', 'Frozen, V-JEPA', '0.51', '0.59'],
    ['MOSEI', 'Frozen, alignment', '0.49', '**0.87**'],
    ['MOSEI', 'Fine-tuned / supervised', '0.50', '0.50'],
    ['COCO', 'Frozen', '0.50', '**0.84 to 0.91**'],
    ['COCO', 'Fine-tuned', '0.50', '0.58'],
  ], [1800, 3000, 2000, 2560]),
  gap(),
  P('On both datasets **sigma cannot tell a damaged input from a clean one** (AUROC about 0.50; on COCO between 0.10 and 0.52 across the noise and swap cases). The disagreement between frozen experts does carry a clear signal (up to 0.87 on MOSEI and 0.91 on COCO), but PoE does not use it, and training the experts with labels erases it. Calibration cannot repair this either: the best coverage reached on MOSEI with noisy text is 0.878, because no correction can react to a problem the model does not see. Risk-coverage tells a similar story: for trained models, keeping only the 80% most confident clips lowers the MOSEI error to 0.58 to 0.60, but for frozen V-JEPA experts sigma says almost nothing about which predictions are wrong.'),

  H2('4.6 Additional Experiments'),
  H3('4.6.1 Reproducing the Base Paper with More Seeds'),
  P('We ran the original VJEPA "noisy TV" experiment ' + cite('vjepa') + ' with the author\'s code unchanged. It reproduces the published five-seed table to three decimal places. We then ran it on 10 new seeds (Table 6, Figure 3).'),
  tableTitle('Table 6: VJEPA noisy TV experiment, signal R squared (higher is better)'),
  table(['Model', 'Author seeds (5): median', 'Author seeds: worst', 'New seeds (10): median', 'New seeds: worst'], [
    ['VAE', '0.009', '-1.874', '-0.498', '-6.334'],
    ['AR', '0.110', '-0.490', '-0.156', '-5.610'],
    ['JEPA', '**0.693**', '**0.660**', '**0.679**', '**-0.153**'],
    ['VJEPA', '0.563', '0.202', '0.459', '-6.435'],
    ['BJEPA', '0.176', '-0.574', '0.458', '-1.473'],
  ], [1560, 1950, 1950, 1950, 1950]),
  ...figure('huang_reproduction.png', 5.6, 1199, 472, 'Figure 3: Reproduction of the VJEPA experiment. Left: median and spread. Right: every seed. One new seed breaks four of the five models.'),
  P('The main claim holds against reconstruction: VJEPA beats the VAE in 9 of 10 new seeds. However, a plain (non-variational) JEPA beats VJEPA in 7 of 10 seeds, and one new seed makes four of the five models fail while JEPA stays stable. Five seeds were not enough to see this, and the variational models are less stable than the original results suggest.'),
  H3('4.6.2 Additional Fusion Baselines (MoNIG, Concatenation, S-JEPA)'),
  P('We also compared MoNIG ' + cite('monig') + ', the evidential method described in Section 2.7. We also tested simple concatenation of the expert outputs and S-JEPA experts ' + cite('sjepa') + ', a JEPA variant with a random latent variable.'),
  P('Concatenation passes all beliefs, together with their availability flags, through a small network:', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('concat'),
  ...bullets([
    '**MoNIG** ranks errors best on MOSEI (rank correlation 0.20 against -0.02 for frozen PoE) and has the best clean NLL on COCO (0.909 against 0.959), but its ranges are the least honest when an input is damaged: it covers only 0.70 of clips with noisy MOSEI text and 0.76 on COCO with one broken input, against 0.82 for PoE.',
    '**Concatenation** gives the best average NLL with frozen experts on MOSEI (1.380 against 1.422 for PoE).',
    '**S-JEPA** experts behave like V-JEPA experts. None of these changes the overall picture of Section 4.2.',
  ]),
  H3('4.6.3 Multimodal Noisy TV: a Noise Input and a Shared Distractor'),
  P('VJEPA\'s author argues that predicting in latent space ignores unpredictable noise (the "noisy TV" problem ' + cite('burda') + '). We tested this in the multimodal setting. When a fourth input of pure noise is added, PoE gives it only 3 to 5% of the weight with JEPA-pretrained experts, against 31% with reconstruction experts, so **JEPA pretraining does help PoE ignore a pure-noise input**. However, when a slowly changing distractor is mixed into every input, every self-supervised method loses the sentiment: the amount of sentiment a linear probe can read from the fused summary falls from 0.33 to 0.07 for V-JEPA. The claim does not hold when the same noise is shared by all inputs.'),
  H3('4.6.4 First Steps Towards Handling Corrupted Inputs'),
  ...bullets([
    '**Variational target:** making the pretraining target the text expert\'s full Gaussian instead of a single point lets sigma pick out noisy text much better (AUROC 0.71 instead of 0.38), although sigma still does not grow enough to widen the ranges.',
    '**Cross-examined fusion (CXF):** a frozen "auditor" learns what the experts\' beliefs normally look like together and estimates which expert is likely to be wrong. On COCO it spots the broken input (AUROC 0.75 to 0.95) and lowers the error with one broken input from 0.570 to 0.524 (NLL from 1.213 to 1.055), while matching PoE on clean data. On MOSEI the gain is smaller (0.775 to 0.756), because audio and video carry little information.',
  ]),
  P('With a variational target, the text expert\'s target is itself a Gaussian N(s_{t}, σ_{t}^{2}), and the experts are trained on the expected value of Equation ' + eqn('gnll') + ' under it, which adds one term:', { p: { keepNext: true, spacing: { after: 140, line: 276 } } }),
  eq('vt'),
];

// ---------- 4. System diagram ----------
const diagram = [
  H1('5. System Diagram'),
  ...figure('system.png', 6.5, 1794, 756, 'Figure 4: The proposed system. Each input is first preprocessed (Section 3.3). Stage 1 pretrains one expert per input without labels; stage 2 fuses the available experts\' beliefs (PoE as the main rule) and predicts a score with its uncertainty. Availability flags tell the fusion rule which inputs are missing. For MS-COCO the three inputs are the image and two captions.'),
];

// ---------- 5. Goals for FYP-II ----------
const goals = [
  H1('6. Goals For FYP-II', false),
  P('FYP-I shows that the system handles missing inputs well, but does not yet notice inputs that are present but corrupted. FYP-II will build on these findings in the following broad directions.'),
  H2('6.1 Model Enhancement'),
  ...bullets([
    'Improve how the system responds to corrupted or unreliable inputs, so that its uncertainty better reflects the quality of the information it receives.',
    'Explore changes to the experts, the fusion mechanism or the training process, guided by what FYP-I revealed.',
  ]),
  H2('6.2 Evaluation'),
  ...bullets([
    'Test the system in a wider range of conditions and on additional data where appropriate.',
    'Keep the same emphasis on accuracy, calibration and failure detection used in FYP-I.',
  ]),
  H2('6.3 System Development'),
  ...bullets([
    'Bring the most useful parts of the work together into a complete, documented system.',
    'Release the code and results so that they can be reproduced.',
  ]),
];

// ---------- 6. Conclusion ----------
const concl = [
  H1('7. Conclusion'),
  P('This FYP-I phase has built and evaluated the multimodal fusion system described in our proposal, with variational JEPA-style experts and Product-of-Experts fusion, on two datasets. The key accomplishments are:'),
  ...numbered([
    '**System implementation:** a complete pipeline with one probabilistic expert per input, four pretraining objectives, three training settings and several fusion rules.',
    '**Systematic evaluation:** tests with complete, missing, noisy and swapped inputs on CMU-MOSEI and MS-COCO, each repeated with three seeds, measuring accuracy, NLL, coverage, tracking ratio and detection.',
    '**Reproduction of the base paper:** a 15-seed reproduction of the VJEPA experiments.',
  ]),
  Label('Key Findings:'),
  ...bullets([
    'PoE is an accurate main fusion rule, and clearly better than MoE when one input dominates.',
    'When an input is reported as missing, the uncertainty rises with the error (fully on MOSEI, partly on COCO), and calibration per input group makes the prediction ranges honest on both datasets.',
    'When an input is silently corrupted, the uncertainty does not react, for every fusion rule tested, and calibration cannot repair this. The disagreement between experts holds the missing signal.',
    'Once the experts are trained with labels, the pretraining method makes little difference to accuracy on these datasets.',
    'The published VJEPA results reproduce exactly, but a plain JEPA beats VJEPA on most new seeds.',
  ]),
  Label('Challenges Overcome:'),
  ...bullets([
    'Built one common test protocol so that very different objectives and fusion rules could be compared fairly.',
    'Ran a large number of experiments within limited free GPU time by caching features and running short, focused tests.',
    'Added a second dataset to check that the findings are not specific to CMU-MOSEI.',
  ]),
  P('These results answer the questions raised in the proposal and identify a clear direction for FYP-II: making the system notice inputs that are present but wrong.'),
];

// ---------- references ----------
function refSection() {
  return [H1('References'), ...order.map((k, i) => new Paragraph({ spacing: { after: 100 }, indent: { left: 440, hanging: 440 },
    children: [new Bookmark({ id: 'ref_' + (i + 1), children: [new TextRun({ text: `[${i + 1}]\t`, font: FONT, size: 20 })] }),
      new ExternalHyperlink({ link: URL[k], children: [new TextRun({ text: REF[k], font: FONT, size: 20, color: '0563C1', underline: {} })] })],
    tabStops: [{ type: TabStopType.LEFT, position: 440 }] }))];
}

const bodyA = [...intro, ...background, ...method, ...results];
const bodyC = [...diagram, ...goals, ...concl];
const FOOT = () => new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
  children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] });
const doc = new Document({
  creator: 'FYP Group', title: 'FYP-I Report: Multimodal Fusion via Variational JEPA',
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 32, bold: true }, paragraph: { spacing: { before: 240, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 22, bold: true }, paragraph: { spacing: { before: 180, after: 100 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
    { reference: 'num', levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
  ] },
  sections: [
    { properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
      children: [...cover, ...toc] },
    { properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 }, pageNumbers: { start: 1 } } },
      footers: { default: FOOT() }, children: bodyA },
    { properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
      footers: { default: FOOT() }, children: [...bodyC, ...refSection()] },
  ],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(require('path').join(__dirname, 'FYP-I_Report.docx'), b); console.log('ok', order.length, 'refs'); });
