"""Score cached features with a detector and write one row per image.

The output CSV is the hand-off to evaluation (src/evaluation/):
    path,label,generator,source,split,degradation,model,score

Ojha baseline:
    python src/models/predict.py --features features/progan_test.npz \
        --ojha-weights weights/fc_weights.pth --name ojha --out scores/ojha_progan_test.csv
Our head:
    python src/models/predict.py --features features/progan_test.npz \
        --checkpoint checkpoints/model_a_seed0.pt --name model_a_seed0 --out scores/a0_progan_test.csv

It also prints a quick AP per (generator, degradation) as a sanity check.
"""

import argparse
from pathlib import Path

from sklearn.metrics import average_precision_score

from heads import load_features, load_ojha_head, load_trained_head, predict_scores


def quick_ap_table(scores_table):
    for (generator, degradation), group in scores_table.groupby(["generator", "degradation"]):
        if group["label"].nunique() < 2:
            print(f"  {generator:15s} {degradation:12s} only one class, AP skipped")
            continue
        ap = average_precision_score(group["label"], group["score"])
        print(f"  {generator:15s} {degradation:12s} AP {ap:.4f}  (n={len(group)})")


def main():
    parser = argparse.ArgumentParser(description="Score cached features with a detector head.")
    parser.add_argument("--features", required=True)
    model_choice = parser.add_mutually_exclusive_group(required=True)
    model_choice.add_argument("--ojha-weights", help="fc_weights.pth from UniversalFakeDetect")
    model_choice.add_argument("--checkpoint", help="checkpoint from train_head.py")
    parser.add_argument("--name", required=True, help="model name written in the CSV")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.ojha_weights:
        head = load_ojha_head(args.ojha_weights)
    else:
        head = load_trained_head(args.checkpoint)
    features, metadata = load_features(args.features)

    scores_table = metadata.copy()
    scores_table["model"] = args.name
    scores_table["score"] = predict_scores(head, features)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    scores_table.to_csv(args.out, index=False)
    print(f"Wrote {len(scores_table)} scores to {args.out}")
    quick_ap_table(scores_table)


if __name__ == "__main__":
    main()
