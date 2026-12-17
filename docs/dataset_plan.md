# Dataset plan

**Where the data lives:** Kaggle private datasets (free, attach directly to
GPU notebooks, shareable with teammates). Never on GitHub, never on laptops.
Download big files *inside* a Kaggle notebook (Internet: on), not at home.
Name them `forensight-<part>-v<N>`, e.g. `forensight-gate1-v0`.

## 1. Sources (all public)

| Part | Source | What we take | Size | Link |
|---|---|---|---|---|
| Train: GAN | CNNDetection `progan_val.zip` | ProGAN fake + LSUN real, 20 classes | 0.8 GB | [HF sywang/CNNDetection](https://huggingface.co/datasets/sywang/CNNDetection) |
| Test: same GAN | CNNDetection `progan_testset.zip` | ProGAN test | 0.8 GB | same |
| Train: diffusion | Tiny-GenImage | Stable Diffusion v1.4 fakes + ImageNet reals (filter by generator label) | 14+4 shards × ~0.45 GB | [HF TheKernel01/Tiny-GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) |
| Test: unseen GANs | CNNDetection `CNN_synth_testset.zip` | BigGAN, CycleGAN, StyleGAN, GauGAN, ... (keep only what we use) | 19 GB | same as first row |
| Test: unseen diffusion | Ojha diffusion set | LDM, Glide, DALL-E (1k real + 1k fake each) | small | [UniversalFakeDetect README](https://github.com/WisconsinAIVision/UniversalFakeDetect) |
| Test: unseen diffusion | Tiny-GenImage other labels | Midjourney, ADM, GLIDE, VQDM, Wukong | (same shards) | as above |
| Real platforms | TrueFake | Same images before and after sharing on **Facebook, Telegram, X** | check | [TrueFake repo](https://github.com/MMLab-unitn/TrueFake-IJCNN25) |
| Real platforms | Self-collected (Kinza) | Our test images sent through **WhatsApp and Instagram** (not in TrueFake) | ~100–150 per platform | — |

Licences: CNNDetection and Tiny-GenImage are CC BY-NC-SA 4.0 (non-commercial,
fine for research). Record every licence in `src/data_pipeline/LICENSES.md`.

## 2. Format matching (the most important rule)

Real photos are JPEG, generated images are PNG, so a detector can cheat by
detecting "JPEG = real". For **every** image of **both** classes:

1. Center-crop to 256×256 **without resizing** (skip images smaller than 256).
2. Save as JPEG with the **same quality rule for both classes**
   (proposal: same JPEG history; suggestion: fixed q=95, seeded if random).
   This is the `clean` condition.
3. Keep the step-1 crop as PNG too, labelled `unmatched`: needed for RQ4
   (how much does the gap change without format matching?).
4. All degraded versions are made **from the `clean` file**.

## 3. Degradation conditions (one seeded PIL function, 4:2:0 subsampling)

| Name | What | When |
|---|---|---|
| `clean` | format-matched, see above | Gate 1 |
| `jpeg90`, `jpeg75`, `jpeg60`, `jpeg40` | re-save at that JPEG quality | Gate 1 |
| `resize0.75`, `resize0.5` | downscale (bicubic), then JPEG q=95 | Gate 2 |
| `multi2`, `multi3` | (resize 0.9 → JPEG 75) repeated 2 / 3 times | Gate 2 |
| `wa_sim`, `ig_sim`, `x_sim` | approximate platform presets (labelled as approximations) | Gate 2 |

## 4. Manifest (the hand-off between all of us)

One CSV row per image file: `path,label,generator,source,split,degradation`
- `label`: 0 real, 1 fake. `split`: train / val / test, **by generator**, never random.
- `src/data_pipeline/make_manifest.py` builds it from `0_real/1_fake` folders.

## 5. Size targets (enough for a frozen-CLIP linear head)

| Set | Real | Fake |
|---|---|---|
| Gate 1 (v0): ProGAN train / test | 1,000 / 1,000 | 1,000 / 1,000 |
| v1 train: ProGAN + SD v1.4 | ~4,000 | ~4,000 |
| v1 test: each unseen generator | 500 | 500 |
| Real platform tests | TrueFake subset + ~300 self-collected | |
