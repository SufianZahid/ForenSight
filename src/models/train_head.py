"""Train a linear head on cached CLIP features (Model A or Model B).

Model A: train on clean features only.
    python src/models/train_head.py --features features/train.npz \
        --degradations clean --seed 0 --out checkpoints/model_a_seed0.pt
Model B: train on clean + degraded features.
    python src/models/train_head.py --features features/train.npz \
        --degradations clean,jpeg90,jpeg75,jpeg60,jpeg40 --seed 0 --out checkpoints/model_b_seed0.pt

Only rows with split == "train" are used for training; rows with
split == "val" (if any) are used to report validation AP after training.
"""

import argparse
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from heads import LinearHead, load_features, predict_scores


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_rows(metadata, split, degradations):
    mask = (metadata["split"] == split) & metadata["degradation"].isin(degradations)
    return np.flatnonzero(mask.to_numpy())


def train(features, labels, epochs, lr, batch_size, seed):
    set_seed(seed)
    head = LinearHead()
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed)  # makes batch order reproducible
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(features), generator=generator)
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            loss = loss_fn(head(features[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"  epoch {epoch:3d}  loss {total_loss / len(order):.4f}")
    return head.eval()


def main():
    parser = argparse.ArgumentParser(description="Train a linear head on cached CLIP features.")
    parser.add_argument("--features", required=True, help=".npz from extract_features.py")
    parser.add_argument("--degradations", default="clean", help="comma-separated conditions to train on")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out", required=True, help="checkpoint .pt path")
    args = parser.parse_args()

    degradations = args.degradations.split(",")
    features, metadata = load_features(args.features)
    train_rows = select_rows(metadata, "train", degradations)
    if len(train_rows) == 0:
        raise SystemExit(f"No train rows with degradation in {degradations}")
    labels = torch.tensor(metadata["label"].to_numpy()[train_rows], dtype=torch.float32)
    print(f"Training on {len(train_rows)} rows ({int(labels.sum())} fake), "
          f"degradations={degradations}, seed={args.seed}")

    head = train(features[train_rows], labels, args.epochs, args.lr, args.batch_size, args.seed)

    val_rows = select_rows(metadata, "val", degradations)
    if len(val_rows) > 0:
        scores = predict_scores(head, features[val_rows])
        val_ap = average_precision_score(metadata["label"].to_numpy()[val_rows], scores)
        print(f"Validation AP: {val_ap:.4f} on {len(val_rows)} rows")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    config = vars(args) | {"num_train_rows": int(len(train_rows)),
                           "torch": str(torch.__version__), "python": platform.python_version()}
    torch.save({"state_dict": head.state_dict(), "config": config}, out_path)
    out_path.with_suffix(".json").write_text(json.dumps(config, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
