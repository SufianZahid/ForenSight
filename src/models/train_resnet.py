"""Train a non-CLIP baseline: ResNet-50 fine-tuned end to end (Wang et al. 2020 style).

Unlike the CLIP heads, the whole network is trained on the images themselves.
Starts from ImageNet weights, one output logit (fake if > 0).
After training it scores every TEST image and writes the same CSV format as
predict.py, so src/evaluation/evaluate.py reads it directly.

ResNet A (clean only):
    python src/models/train_resnet.py --manifest .../manifest.csv --data-root .../forensight \
        --degradations clean --seed 0 --name resnet_a_seed0 --out-dir out/
ResNet B (clean + JPEG levels): --degradations clean,jpeg90,jpeg75,jpeg60,jpeg40 --name resnet_b_seed0

Preprocessing: train = random 224 crop + horizontal flip; test = center 224 crop.
No resizing (same rule as the CLIP features). No validation split exists in
gate1-v0, so it trains a fixed number of epochs and keeps the last model.
"""

import argparse
import json
import platform
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CROP_SIZE = 224

TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomCrop(CROP_SIZE, pad_if_needed=True),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
TEST_TRANSFORM = transforms.Compose([
    transforms.CenterCrop(CROP_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class ManifestImages(Dataset):
    def __init__(self, table, data_root, transform):
        self.paths = table["path"].tolist()
        self.labels = table["label"].astype(int).tolist()
        self.data_root = Path(data_root)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.data_root / self.paths[index]) as image:
            return self.transform(image.convert("RGB")), self.labels[index]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_resnet50():
    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    return model


def train(model, loader, epochs, lr, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss, seen = 0.0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.float().to(device)
            loss = loss_fn(model(images).squeeze(1), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            seen += len(labels)
        print(f"  epoch {epoch:2d}  loss {total_loss / seen:.4f}")
    return model.eval()


def predict(model, loader, device):
    scores = []
    with torch.no_grad():
        for images, _ in loader:
            scores.append(torch.sigmoid(model(images.to(device)).squeeze(1)).cpu())
    return torch.cat(scores).numpy()


def main():
    parser = argparse.ArgumentParser(description="Fine-tune ResNet-50 as a non-CLIP detector.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--degradations", default="clean", help="comma-separated conditions to train on")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", required=True, help="model name, e.g. resnet_a_seed0")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = pd.read_csv(args.manifest)
    degradations = args.degradations.split(",")

    train_table = manifest[(manifest["split"] == "train") & manifest["degradation"].isin(degradations)]
    test_table = manifest[manifest["split"] == "test"].reset_index(drop=True)
    print(f"{args.name}: training on {len(train_table)} images, degradations={degradations}")

    shuffle_generator = torch.Generator().manual_seed(args.seed)  # reproducible batch order
    train_loader = DataLoader(ManifestImages(train_table, args.data_root, TRAIN_TRANSFORM),
                              batch_size=args.batch_size, shuffle=True, generator=shuffle_generator,
                              num_workers=args.workers)
    test_loader = DataLoader(ManifestImages(test_table, args.data_root, TEST_TRANSFORM),
                             batch_size=args.batch_size, num_workers=args.workers)

    model = train(build_resnet50().to(device), train_loader, args.epochs, args.lr, device)

    out_dir = Path(args.out_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "scores").mkdir(parents=True, exist_ok=True)
    config = vars(args) | {"num_train_images": len(train_table), "torch": str(torch.__version__),
                           "torchvision": str(torchvision.__version__), "python": platform.python_version()}
    torch.save({"state_dict": model.state_dict(), "config": config},
               out_dir / "checkpoints" / f"{args.name}.pt")
    (out_dir / "checkpoints" / f"{args.name}.json").write_text(json.dumps(config, indent=2))

    scores_table = test_table.copy()
    scores_table["model"] = args.name
    scores_table["score"] = predict(model, test_loader, device)
    scores_table.to_csv(out_dir / "scores" / f"{args.name}.csv", index=False)
    print(f"Wrote {len(scores_table)} test scores for {args.name}")


if __name__ == "__main__":
    main()
