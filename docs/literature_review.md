# Literature review: ForenSight vs. prior work

Full table (authors, year, venue, method, findings, relevance, links):
[`literature_review.xlsx`](literature_review.xlsx). It is rebuilt with
`python tools/build_literature.py`. The paper PDFs are in `papers/`, which is
local only and not uploaded.

*Compiled 17 Dec 2026. The key findings are summaries of each paper's
abstract and main claims; check the numbers in the PDF before citing them.*

## 1. What the field already knows

1. **CLIP features generalise.** A frozen CLIP encoder plus a linear head,
   trained on one GAN, detects images from unseen generators (Ojha et al.,
   CVPR 2023). Using intermediate CLIP layers improves this further (RINE,
   ECCV 2024).
2. **Compression hurts detectors.** This holds from FaceForensics++ (2019)
   to recent real-platform datasets: TrueFake (2025) and RRDataset
   (ICCV 2025, 8 platforms, 2–6 re-shares). Most detectors lose substantial
   accuracy after real sharing.
3. **Augmentation helps, but not reliably.** Wang et al. (2020) and
   Cozzolino et al. (2024) report that blur/JPEG augmentation makes
   detectors robust. However, AIGIBench (NeurIPS 2025) finds that common
   augmentations give *limited* benefit on real-world data. A 2026 study
   notes that JPEG augmentation often fails on unseen compression levels.
4. **Datasets are biased.** In popular datasets the real images are JPEGs
   and the fakes are PNGs with fixed sizes. Detectors learn this shortcut
   (Grommelt et al., ECCV-W 2024). Removing the bias raised cross-generator
   accuracy by more than 11 points. B-Free (CVPR 2025) removes content bias
   by generating fakes from the real images themselves.
5. **2026 practice.** The NTIRE 2026 robust-detection challenge was won with
   realistic *multi-stage* degradation chains, not single JPEG levels.

## 2. Is our proposal better?

| Aspect | Verdict | Why |
|---|---|---|
| Core idea (clean vs. compression-augmented CLIP head) | **Not new** | Already shown by Wang 2020 and Cozzolino 2024 |
| Dataset design | **At risk** | COCO/ImageNet real = JPEG, SD fake = PNG, so the shortcut bias applies to us |
| Degradation model | On par | Graded JPEG + resize + multi-pass matches recent practice |
| Evaluation | Weaker | Simulated degradation only; recent work tests on real shared images |
| Reproducibility | Good | Seeds, checkpoints and versions logged |

As written, the project is a solid **course project**. For a **research
paper** it needs one sharper claim.

## 3. Proposed improvements (to agree as a team)

All of these keep the proposal's scope. They add no new tools and only a
little compute.

1. **Bias-controlled data (must do).** Re-encode real and fake images to the
   same format and size before any experiment. Report one "bias check":
   accuracy of Model A on format-matched vs. unmatched data.
2. **Real-world transfer test (main new claim).** Train on *simulated*
   degradation and test on *real* platform re-uploads (a public subset of
   TrueFake and/or RRDataset). Sharper research question: *does simulated
   compression augmentation transfer to real social-media processing?* The
   recent literature leaves this open.
3. **Realistic degradation chain.** In Model B, use random chains
   (resize → JPEG → re-encode 1–5×). Hold out part of the JPEG quality
   range to test unseen levels.
4. **Multi-layer CLIP head (cheap upgrade).** Compare last-layer features
   (UnivFD style) with intermediate-layer features (RINE style) under
   compression. The backbone is frozen, so this only adds a feature-caching
   step.

## 4. Datasets we can combine

See the **Datasets** sheet. In short: CNNDetection (GANs), the GenImage
Stable Diffusion subsets, the UnivFD diffusion test set, COCO/ImageNet
(real), and TrueFake / RRDataset (real social-media tests).

**Note on dataset size:** we only train a small head on a frozen CLIP
encoder, so a few thousand images per class is enough (Cozzolino 2024 used
about 1k). **Diversity and bias control matter more than size.** Tens of
thousands of well-matched images will beat millions of biased ones, and fit
in the time we have.
