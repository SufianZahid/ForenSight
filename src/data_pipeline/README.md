# src/data_pipeline: dataset and degradation pipeline

**Owner: Mohsin**

Planned contents:
- Download/collect scripts for real (COCO/ImageNet) and fake (Stable Diffusion,
  ProGAN/CycleGAN/BigGAN/StyleGAN) images
- Format/size matching (same file format and resolution for real and fake)
- Degradation pipeline: JPEG quality grid, resizing, multi-pass re-encoding
- A manifest CSV per split: `path,label,generator,split,degradation`
- `LICENSES.md`: source and licence of every dataset used

Datasets themselves go in the top-level `data/` folder, which is never committed.
