"""Shared pieces: loading cached features and the linear detection head."""

import numpy as np
import pandas as pd
import torch

FEATURE_DIM = 768  # CLIP ViT-L/14 image embedding size


class LinearHead(torch.nn.Module):
    """One linear layer on CLIP features -> one logit (fake if > 0)."""

    def __init__(self, dim=FEATURE_DIM):
        super().__init__()
        self.fc = torch.nn.Linear(dim, 1)

    def forward(self, features):
        return self.fc(features).squeeze(1)


def load_ojha_head(weights_path):
    """Ojha et al. (CVPR 2023) release only their final linear layer
    (fc_weights.pth: weight [1, 768], bias [1]). On top of the same frozen
    CLIP ViT-L/14 features it is their full detector."""
    head = LinearHead()
    head.fc.load_state_dict(torch.load(weights_path, map_location="cpu"))
    return head.eval()


def load_trained_head(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    head = LinearHead()
    head.load_state_dict(checkpoint["state_dict"])
    return head.eval()


def load_features(npz_path):
    """Return (features as float32 tensor, metadata DataFrame with manifest columns)."""
    data = np.load(npz_path, allow_pickle=False)
    features = torch.from_numpy(data["features"].astype(np.float32))
    metadata = pd.DataFrame({name: data[name] for name in data.files if name != "features"})
    metadata["label"] = metadata["label"].astype(int)
    return features, metadata


def predict_scores(head, features, batch_size=4096):
    """Probability of 'fake' for every feature row."""
    scores = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            logits = head(features[start:start + batch_size])
            scores.append(torch.sigmoid(logits))
    return torch.cat(scores).numpy()
