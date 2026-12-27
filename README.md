# ForenSight

**Robustness of AI-Generated Image Detectors to Compression and Social-Media Re-Upload**

Course: Image Processing (Theory + Lab), Dr. Qurat ul Ain
Track: B-18, Generative AI and Trust
Team: Sufian, Mohsin, Kinza

> New to Git? Start with the **[Git setup and daily workflow guide](docs/git_guide.md)**.

---

## 1. What we are doing

AI-generated images now look like real photos. Detectors that spot them are
usually tested on clean, uncompressed images. Images shared online, however,
are compressed and re-encoded again and again (WhatsApp, Instagram, X).

ForenSight answers two questions:

1. **How much detection accuracy is lost** when images are compressed,
   resized and re-uploaded?
2. **Does training with compression augmentation close that gap**, including
   on images that were *really* shared on social networks?

## 2. How we are doing it

```
 Real images (COCO / ImageNet)  ─┐
                                 ├─► format/size matching ─► train / test split by SOURCE
 Fake images (SD, ProGAN, ...)  ─┘                                      │
                                                                        ▼
                         degradation pipeline: JPEG quality grid, resize, multi-pass re-encode
                                                                        │
                    ┌───────────────────────────────┬───────────────────┴──────────────┐
                    ▼                               ▼                                  ▼
       Baseline: UnivFD (Ojha 2023)     Model A: CLIP head, clean       Model B: CLIP head,
       pretrained, not retrained        training                        compression-augmented training
                    └───────────────────────────────┴──────────────────────────────────┘
                                                    ▼
             evaluation: accuracy / AP vs. compression severity, per generator,
                         + real social-media test images
```

- **Backbone:** frozen CLIP ViT-L/14 image encoder (OpenCLIP). Only a small
  classification head is trained, so training is fast.
- **Model A:** head trained on clean images.
- **Model B:** the same head trained with random JPEG, resizing and
  re-encoding applied to the training images.
- **Model C (optional):** a small CNN baseline, only if time allows.
- **Baseline:** the public pretrained detector of Ojha et al., CVPR 2023.
- **Data split:** by generator/source, never randomly, so test generators
  are unseen in training.
- **Real-world test (added after literature review):** besides simulated
  degradation, we test on images that were really shared on social networks
  (public TrueFake / RRDataset subsets).
- **Bias control (added after literature review):** real and fake images are brought to the same format and
  size first. Otherwise a detector can learn "JPEG = real" instead of
  "generated = fake" (see Grommelt et al. 2024 in the literature sheet).
- **Reproducibility:** fixed seeds, saved checkpoints, logged library and
  model versions.
- **Compute:** feature extraction and training run on free Google Colab /
  Kaggle GPUs; light scripts run on our laptops.

## 3. Team and tasks

| Member | Role | Tasks | Code folder |
|---|---|---|---|
| **Sufian** | Model design and training | OpenCLIP feature extractor; Models A and B; non-CLIP (ResNet-50) baseline; augmentation ablation; leave-one-platform-out runs; extensions (multi-layer CLIP, threshold recalibration) | [`src/models/`](src/models/) |
| **Mohsin** | Dataset and degradation pipeline | Licensed real and fake sources; format-matched manifest; seeded degradation function; cached degraded set; datasheet | [`src/data_pipeline/`](src/data_pipeline/) |
| **Kinza** | Evaluation and documentation | Evaluation script and metric tables; real re-upload collection (WhatsApp, Instagram, X); plots; novelty notes; report and paper draft | [`src/evaluation/`](src/evaluation/) |

The **manifest CSV** (`path,label,generator,source,split,degradation`) is the
interface between the three parts, so everyone can work in parallel.

Everyone commits their own work under their own name, so individual
contributions are visible in the commit history.

## 4. Timeline

| Dates | Milestone |
|---|---|
| 14–20 Dec | Data v0, Model A. **Gate 1 (20 Dec):** Ojha vs. Model A across JPEG levels on small data |
| 21–27 Dec | Full data, Model B. **Gate 2 (27 Dec):** all main result tables exist, even if rough |
| 28 Dec–1 Jan | **Course report due 29 Dec 2026.** Results freeze for the paper 1 Jan |
| 4 Jan–8 Feb | Extra experiments, paper writing, review and anonymisation |
| 11 Feb 2027 | ICIAP 2027 round 1 deadline (round 2 on 15 Apr is the fallback) |

## 5. Status and results so far

**Done (Gate 1):** format-matched ProGAN dataset (1,000 real + 1,000 fake images
for training and the same for testing, 6 versions of each), Ojha baseline,
CLIP Models A and B, and ResNet-50 A and B, with 3 seeds per trained model.

| Model (ProGAN test) | AP clean | AP at JPEG q40 | Accuracy at q40 |
|---|---|---|---|
| Ojha (UnivFD), pretrained | 1.000 | 0.993 | 0.956 |
| CLIP A (clean training) | 0.999 | 0.962 | 0.886 |
| CLIP B (clean + JPEG training) | 0.999 | 0.989 | 0.944 |
| ResNet-50 A (clean training) | 0.972 | 0.870 | 0.721 |
| ResNet-50 B (clean + JPEG training) | 0.964 | 0.923 | 0.836 |

![AP and accuracy against JPEG quality](results/gate1_jpeg_curves.png)

Full table: [`results/gate1_table.md`](results/gate1_table.md). Raw metrics:
[`results/gate1_metrics.csv`](results/gate1_metrics.csv).

**Limits of these results:** one generator only (ProGAN, in both training and
test), and Model B is tested on the same JPEG levels it was trained on.

**Not done yet:** unseen generators, resize and multi-pass degradations, real
platform re-uploads, the format-bias comparison, and bootstrap confidence intervals.

The image dataset and the trained checkpoints are stored as private Kaggle
datasets (`forensight-gate1-v0`, `forensight-models-v0`); access on request.

## 6. Repository layout

```
src/
  data_pipeline/  dataset building + degradation pipeline (Mohsin)
  models/       baseline, Model A, Model B training        (Sufian)
  evaluation/   metrics, plots, result tables              (Kinza)
notebooks/      Colab / Kaggle notebooks
tools/          helper scripts (literature sheet builder)
docs/           literature review, git guide, report drafts
results/        final figures and tables
papers/         reference PDFs (local only, not uploaded; see papers/README.md)
data/           datasets (local only, never committed: too large)
proposal/       the project proposal
```

## 7. Getting started

```bash
git clone https://github.com/SufianZahid/ForenSight.git
cd ForenSight
pip install -r requirements.txt     # light work locally; heavy runs on Colab
```

On Colab, open a notebook from `notebooks/`, select **Runtime → GPU**, then run
the cells. Datasets are never committed; each script documents where to
download its data.

## 8. References

The full reading list (19 papers with authors, year, venue, method, key
findings and relevance) is in
**[`docs/literature_review.xlsx`](docs/literature_review.xlsx)**, and a written
summary of how we compare to prior work is in
**[`docs/literature_review.md`](docs/literature_review.md)**.

Main references from the proposal:

1. U. Ojha, Y. Li, Y. J. Lee. *Towards Universal Fake Image Detectors that
   Generalize Across Generative Models.* CVPR 2023.
2. A. Rössler et al. *FaceForensics++: Learning to Detect Manipulated Facial
   Images.* ICCV 2019.
3. D. Hendrycks, T. Dietterich. *Benchmarking Neural Network Robustness to
   Common Corruptions and Perturbations.* ICLR 2019.
