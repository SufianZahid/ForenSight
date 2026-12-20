"""Extract frozen CLIP ViT-L/14 image features for every image in a manifest.

CLIP stays frozen, so we run it once per image and cache the 768-d features.
All heads (Ojha baseline, Model A, Model B) are then trained/tested on the cache.

Run on a GPU (Kaggle/Colab):
    python src/models/extract_features.py \
        --manifest manifests/progan_test.csv --data-root /kaggle/input/forensight-raw \
        --out features/progan_test.npz
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import PIL
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

# OpenAI CLIP normalisation constants (same as Ojha et al.)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CROP_SIZE = 224


def to_clip_input(image):
    """The ONE preprocessing rule for every image and condition.

    Center-crop 224x224 WITHOUT resizing, as Ojha et al. do at test time,
    because resizing smooths away generation artifacts. Only images smaller
    than 224 px (e.g. after strong downscaling) are first upscaled so that
    their short side is 224.
    """
    image = image.convert("RGB")
    if min(image.size) < CROP_SIZE:
        image = TF.resize(image, CROP_SIZE, interpolation=InterpolationMode.BICUBIC)
    image = TF.center_crop(image, CROP_SIZE)
    return TF.normalize(TF.to_tensor(image), CLIP_MEAN, CLIP_STD)


class ManifestImages(Dataset):
    def __init__(self, paths, data_root):
        self.paths = list(paths)
        self.data_root = Path(data_root)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.data_root / self.paths[index]) as image:
            return to_clip_input(image)


def library_versions():
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "open_clip": open_clip.__version__,
        "pillow": PIL.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", required=True, help="CSV: path,label,generator,source,split,degradation")
    parser.add_argument("--data-root", required=True, help="folder that manifest paths are relative to")
    parser.add_argument("--out", required=True, help="output .npz file")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU found, this will be very slow.")

    manifest = pd.read_csv(args.manifest)
    print(f"{len(manifest)} images from {args.manifest}")

    # ViT-L/14 with the original OpenAI weights, the backbone Ojha et al. use.
    # The OpenAI weights were trained with QuickGELU; plain "ViT-L-14" uses GELU
    # and gives slightly wrong features (OpenCLIP warns "QuickGELU mismatch").
    model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai",
                                                        force_quick_gelu=True)
    model = model.to(device).eval()

    loader = DataLoader(ManifestImages(manifest["path"], args.data_root),
                        batch_size=args.batch_size, num_workers=args.workers)
    batches = []
    with torch.no_grad():
        for number, images in enumerate(loader, start=1):
            batches.append(model.encode_image(images.to(device)).float().cpu().numpy())
            if number % 20 == 0:
                print(f"  {number * args.batch_size} / {len(manifest)}")
    features = np.concatenate(batches)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # dtype=str gives plain text arrays; newer pandas returns "object" arrays,
    # which np.load(allow_pickle=False) refuses to read back.
    columns = {name: np.asarray(manifest[name].astype(str), dtype=str) for name in manifest.columns}
    np.savez_compressed(out_path, features=features, **columns)

    info = {"manifest": args.manifest, "num_images": len(manifest), "model": "ViT-L-14 / openai, QuickGELU",
            "preprocessing": "center-crop 224 without resize (upscale only if < 224)",
            "versions": library_versions()}
    out_path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(f"Saved {features.shape} features to {out_path}")


if __name__ == "__main__":
    main()
