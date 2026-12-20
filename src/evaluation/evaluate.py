"""Compute detection metrics from score CSVs written by src/models/predict.py.

Input: one or more CSVs with columns
    path,label,generator,source,split,degradation,model,score
Model names ending in "_seed<N>" (e.g. model_a_seed0) are grouped as one
model; the table reports mean and standard deviation over the seeds.

    python src/evaluation/evaluate.py --scores scores/*.csv --split test \
        --out results/gate1_metrics.csv

Metrics per (model, generator, degradation):
    AP, AUC            threshold-free, the primary metrics
    acc@0.5            accuracy at the fixed threshold 0.5
    real_acc, fake_acc accuracy on each class at 0.5 (shows where errors are)
    best_acc           accuracy at the best threshold on this same data
                       (an oracle upper bound, as reported by Ojha et al.)
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

METRICS = ["AP", "AUC", "acc@0.5", "real_acc", "fake_acc", "best_acc"]


def best_threshold_accuracy(labels, scores):
    """Highest accuracy over all thresholds (one per ROC point)."""
    false_pos_rate, true_pos_rate, _ = roc_curve(labels, scores)
    num_fake = labels.sum()
    num_real = len(labels) - num_fake
    correct = true_pos_rate * num_fake + (1 - false_pos_rate) * num_real
    return correct.max() / len(labels)


def metrics_for(group):
    labels = group["label"].to_numpy()
    scores = group["score"].to_numpy()
    predicted_fake = scores > 0.5
    return {
        "AP": average_precision_score(labels, scores),
        "AUC": roc_auc_score(labels, scores),
        "acc@0.5": (predicted_fake == labels).mean(),
        "real_acc": (~predicted_fake[labels == 0]).mean(),
        "fake_acc": predicted_fake[labels == 1].mean(),
        "best_acc": best_threshold_accuracy(labels, scores),
        "n": len(labels),
    }


def split_model_and_seed(model_name):
    """'model_a_seed2' -> ('model_a', 2); 'ojha' -> ('ojha', 0)."""
    base, marker, seed = model_name.rpartition("_seed")
    if marker and seed.isdigit():
        return base, int(seed)
    return model_name, 0


def load_scores(patterns):
    files = sorted({path for pattern in patterns for path in glob.glob(pattern)})
    if not files:
        raise SystemExit(f"No score files match {patterns}")
    print(f"Reading {len(files)} score files")
    return pd.concat([pd.read_csv(path) for path in files], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Detection metrics from score CSVs.")
    parser.add_argument("--scores", nargs="+", required=True, help="score CSVs (glob patterns allowed)")
    parser.add_argument("--split", default="test", help="which split to evaluate")
    parser.add_argument("--out", required=True, help="output CSV (mean and std per model)")
    args = parser.parse_args()

    scores = load_scores(args.scores)
    scores = scores[scores["split"] == args.split]
    if scores.empty:
        raise SystemExit(f"No rows with split == {args.split}")

    # One row per (model name incl. seed, generator, degradation).
    per_seed_rows = []
    for (model_name, generator, degradation), group in scores.groupby(["model", "generator", "degradation"]):
        if group["label"].nunique() < 2:
            print(f"  skipped {model_name} {generator} {degradation}: only one class")
            continue
        model, seed = split_model_and_seed(model_name)
        per_seed_rows.append({"model": model, "seed": seed, "generator": generator,
                              "degradation": degradation, **metrics_for(group)})
    per_seed = pd.DataFrame(per_seed_rows)

    # Mean and std over seeds (std is 0 for single-seed models such as Ojha).
    keys = ["model", "generator", "degradation"]
    summary = per_seed.groupby(keys)[METRICS].agg(["mean", "std"]).fillna(0.0)
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["num_seeds"] = per_seed.groupby(keys)["seed"].nunique()
    summary = summary.reset_index()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    per_seed.to_csv(out_path.with_name(out_path.stem + "_per_seed.csv"), index=False)
    print(f"Wrote {out_path} and the per-seed table")

    # Quick view: AP (mean) with models as rows and conditions as columns.
    ap_table = summary.pivot_table(index="model", columns="degradation", values="AP_mean")
    print("\nAP (mean over seeds):")
    print(ap_table.round(4).to_string())


if __name__ == "__main__":
    main()
