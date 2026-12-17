"""Reading list for ForenSight.

Each entry is one paper. Authors and titles are fetched from arXiv by
build_literature.py, so only hand-written notes live here.
Fields:
  arxiv     arXiv id
  venue     where it was published (or "arXiv" if preprint only)
  year      year of the venue
  category  Baseline / Core method / Robustness / Dataset / Bias / Benchmark / Background
  method    what the paper does, in one or two sentences
  findings  key findings that matter for us
  relevance how ForenSight uses it, or the gap it leaves for us
"""

PAPERS = [
    {
        "arxiv": "2302.10174",
        "venue": "CVPR", "year": 2023, "category": "Baseline",
        "method": "UnivFD: frozen CLIP ViT-L/14 image features + a single linear layer "
                  "(or nearest neighbour), trained only on ProGAN real/fake images.",
        "findings": "A feature space not trained for real/fake generalises far better to unseen "
                    "generators (diffusion, autoregressive) than a trained CNN. Evaluation is mostly "
                    "on clean images.",
        "relevance": "Our published baseline (Objective 4) and the architecture of Models A and B. "
                     "Its pretrained weights are public, so we evaluate it directly on our degraded test sets.",
    },
    {
        "arxiv": "1912.11035",
        "venue": "CVPR", "year": 2020, "category": "Core method",
        "method": "ResNet-50 trained on ProGAN with blur + JPEG augmentation; releases the "
                  "CNNDetection dataset (ProGAN train, 11+ GAN/other generators for test).",
        "findings": "A detector trained on one GAN generalises to other CNN generators. Blur/JPEG "
                    "augmentation improves both robustness and generalisation.",
        "relevance": "Source of our public GAN images (ProGAN/CycleGAN/BigGAN/StyleGAN). "
                     "Early evidence that augmentation helps. Template for optional Model C.",
    },
    {
        "arxiv": "2211.00680",
        "venue": "ICASSP", "year": 2023, "category": "Core method",
        "method": "Studies detection of diffusion-model images; analyses their frequency artifacts.",
        "findings": "Detectors trained on GANs transfer poorly to diffusion images; training on latent "
                    "diffusion helps. Performance drops under compression and resizing.",
        "relevance": "Justifies including Stable Diffusion images, not only GANs.",
    },
    {
        "arxiv": "2312.00195",
        "venue": "CVPR Workshops", "year": 2024, "category": "Core method",
        "method": "Few-shot CLIP-feature detector (linear SVM on CLIP features) trained with a "
                  "small set of aligned real/fake images plus augmentation.",
        "findings": "With augmentation the CLIP detector is almost insensitive to JPEG, WebP and "
                    "resizing, and works on images taken from social networks.",
        "relevance": "CLOSEST PRIOR WORK: already shows augmentation makes CLIP detectors robust. "
                     "Our contribution must go beyond 'augmentation helps' (see Comparison sheet).",
    },
    {
        "arxiv": "2402.19091",
        "venue": "ECCV", "year": 2024, "category": "Core method",
        "method": "RINE: uses features from intermediate CLIP encoder blocks (not only the last "
                  "layer) with a learned importance weight per block.",
        "findings": "Intermediate blocks keep low-level forensic information lost in the last layer. "
                    "Beats UnivFD on 20 test sets and trains in about one epoch.",
        "relevance": "Cheap upgrade for our head: multi-layer CLIP features. A possible Model B+.",
    },
    {
        "arxiv": "2403.17608",
        "venue": "ECCV Workshops", "year": 2024, "category": "Bias",
        "method": "Audits GenImage for confounders: real images are JPEG with varied sizes, "
                  "fakes are PNG with fixed sizes.",
        "findings": "Detectors learn JPEG and image-size shortcuts. Removing these biases raised "
                    "cross-generator accuracy by more than 11 percentage points and improved JPEG robustness.",
        "relevance": "CRITICAL for our dataset: real (COCO/ImageNet) images are JPEG, fakes are PNG. "
                     "We must format- and size-match real and fake images, or our 'clean' numbers are shortcuts.",
    },
    {
        "arxiv": "2412.17671",
        "venue": "CVPR", "year": 2025, "category": "Bias",
        "method": "B-Free: builds fakes by regenerating real images with Stable Diffusion, so real "
                  "and fake share content; adds content augmentation.",
        "findings": "Bias-free training generalises better, is better calibrated, and stays accurate on "
                    "viral images re-posted on social networks.",
        "relevance": "Shows content alignment matters as much as compression augmentation. "
                     "Its released data may be usable as a test set.",
    },
    {
        "arxiv": "2504.20658",
        "venue": "arXiv", "year": 2025, "category": "Dataset",
        "method": "TrueFake: about 600k real/fake images, a subset actually shared via Facebook, "
                  "X and Telegram.",
        "findings": "State-of-the-art detectors trained on uncompressed data degrade significantly "
                    "on images that were really shared on social networks.",
        "relevance": "Real social-media test set: lets us check whether SIMULATED compression "
                     "training transfers to REAL platform processing.",
    },
    {
        "arxiv": "2509.09172",
        "venue": "ICCV", "year": 2025, "category": "Benchmark",
        "method": "RRDataset: images sent through 2-6 rounds of sharing on 8 platforms "
                  "(WhatsApp, Instagram, Telegram, WeChat, ...) plus re-digitisation; 17 detectors tested.",
        "findings": "Transmission and re-digitisation hurt most detectors. AIDE (uses CLIP semantics) "
                    "was most robust. The best detector reached only 89.59% accuracy.",
        "relevance": "Real multi-pass re-upload test set; validates our multi-pass simulation. "
                     "Shows the problem is not solved.",
    },
    {
        "arxiv": "2505.12335",
        "venue": "NeurIPS (Datasets & Benchmarks)", "year": 2025, "category": "Benchmark",
        "method": "AIGIBench: 23 fake subsets plus real-world social-media images; tests "
                  "degradation robustness, augmentation and test-time preprocessing for 11 detectors.",
        "findings": "Detectors drop sharply on real-world data and common augmentations give only "
                    "LIMITED benefit. Test-time preprocessing (crop vs resize) changes results.",
        "relevance": "Counter-evidence to our hypothesis: augmentation is not guaranteed to help. "
                     "We must report crop vs resize choices and test on real-world data.",
    },
    {
        "arxiv": "2604.11487",
        "venue": "CVPR Workshops (NTIRE)", "year": 2026, "category": "Benchmark",
        "method": "NTIRE 2026 challenge on robust AI-generated image detection in the wild; "
                  "test images include several JPEG levels and neural compression.",
        "findings": "Top teams simulated complex multi-stage degradation chains during training.",
        "relevance": "State of practice in 2026: supports a realistic multi-stage degradation "
                     "chain rather than single JPEG levels.",
    },
    {
        "arxiv": "2306.08571",
        "venue": "NeurIPS (Datasets & Benchmarks)", "year": 2023, "category": "Dataset",
        "method": "GenImage: about 1M+ ImageNet-class image pairs from 8 generators (SD v1.4/1.5, "
                  "Midjourney, ADM, GLIDE, Wukong, VQDM, BigGAN).",
        "findings": "Cross-generator detection is hard; also defines degraded-image tasks "
                    "(low resolution, JPEG, blur).",
        "relevance": "Public Stable Diffusion images for our fake set. Use the bias-corrected "
                     "protocol from 'Fake or JPEG?'.",
    },
    {
        "arxiv": "2505.18660",
        "venue": "arXiv", "year": 2025, "category": "Dataset",
        "method": "So-Fake: 2M+ social-media style images from 35 generators, with an "
                  "out-of-distribution set collected from Reddit.",
        "findings": "Tests robustness to JPEG, resizing and noise; detection and localisation "
                    "of social-media forgeries remain hard.",
        "relevance": "Optional extra real-world test data.",
    },
    {
        "arxiv": "2406.19435",
        "venue": "ICLR", "year": 2025, "category": "Core method",
        "method": "AIDE + Chameleon dataset: combines low-level patch (DCT) features with CLIP "
                  "semantic features; Chameleon holds hard, realistic AI images.",
        "findings": "Many detectors fail on Chameleon. Mixing low-level and semantic cues helps; "
                    "AIDE is later found most robust to transmission (RRDataset).",
        "relevance": "Strong recent comparison method; supports CLIP semantics for robustness.",
    },
    {
        "arxiv": "2312.10461",
        "venue": "CVPR", "year": 2024, "category": "Core method",
        "method": "NPR: detects up-sampling traces through neighbouring pixel relationships.",
        "findings": "Generalises across many generators from ProGAN training.",
        "relevance": "Low-level-artifact detector; likely sensitive to compression, so a useful "
                     "contrast to CLIP features (check in our experiments).",
    },
    {
        "arxiv": "1901.08971",
        "venue": "ICCV", "year": 2019, "category": "Background",
        "method": "FaceForensics++: face manipulation video dataset with raw, light (c23) and "
                  "heavy (c40) H.264 compression.",
        "findings": "Detection accuracy drops strongly as compression increases.",
        "relevance": "Early, well-cited evidence of the compression gap (proposal reference 2).",
    },
    {
        "arxiv": "1903.12261",
        "venue": "ICLR", "year": 2019, "category": "Background",
        "method": "ImageNet-C: 15 corruptions (including JPEG) at 5 severity levels; mCE metric.",
        "findings": "Standard classifiers are fragile to common corruptions; defines the "
                    "graded-severity protocol.",
        "relevance": "Our severity-grid evaluation protocol (proposal reference 3).",
    },
    {
        "arxiv": "2103.00020",
        "venue": "ICML", "year": 2021, "category": "Background",
        "method": "CLIP: image and text encoders trained contrastively on 400M image-text pairs.",
        "findings": "Strong zero-shot transfer and robustness to distribution shift.",
        "relevance": "Backbone of the baseline and of Models A and B.",
    },
    {
        "arxiv": "2112.10752",
        "venue": "CVPR", "year": 2022, "category": "Background",
        "method": "Latent Diffusion Models: diffusion in a VAE latent space; basis of Stable Diffusion.",
        "findings": "High-quality image synthesis at much lower compute.",
        "relevance": "The generator family behind our Stable Diffusion fakes; the VAE leaves traces detectors use.",
    },
]
