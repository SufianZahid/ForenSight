"""Gate 1 results table and figure from the summary CSV written by evaluate.py.

    python src/evaluation/plot_gate1.py --metrics results/gate1_metrics.csv --out-dir results

Writes:
    gate1_table.md        AP and acc@0.5 (mean +- std over seeds) per model and condition
    gate1_jpeg_curves.png AP and acc@0.5 against JPEG quality, one line per model
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no window, just write the file
import matplotlib.pyplot as plt
import pandas as pd

# Column order: PNG ("unmatched") first, then the clean JPEG q95 and the degraded copies.
CONDITIONS = ["unmatched", "clean", "jpeg90", "jpeg75", "jpeg60", "jpeg40"]
CONDITION_LABELS = {"unmatched": "PNG", "clean": "clean (q95)",
                    "jpeg90": "q90", "jpeg75": "q75", "jpeg60": "q60", "jpeg40": "q40"}
# The figure leaves out PNG: its x-axis is JPEG quality only.
CURVE_CONDITIONS = ["clean", "jpeg90", "jpeg75", "jpeg60", "jpeg40"]

# Colour = backbone, line style = training data (A: clean only, B: clean + JPEG).
MODEL_STYLE = {
    "ojha":     ("Ojha (UnivFD)",  "#00b894", "-"),
    "model_a":  ("CLIP A",         "#257de0", "--"),
    "model_b":  ("CLIP B",         "#257de0", "-"),
    "resnet_a": ("ResNet-50 A",    "#f47230", "--"),
    "resnet_b": ("ResNet-50 B",    "#f47230", "-"),
}


def load_metrics(path):
    metrics = pd.read_csv(path)
    unknown = sorted(set(metrics["model"]) - set(MODEL_STYLE))
    if unknown:
        print(f"Note: no style for models {unknown}; they are left out of the figure and table.")
    return metrics[metrics["model"].isin(MODEL_STYLE)]


def write_table(metrics, out_path):
    """Markdown table: one row per model, one column per condition, 'mean +- std'."""
    conditions = [c for c in CONDITIONS if c in set(metrics["degradation"])]
    lines = []
    for metric in ["AP", "acc@0.5"]:
        lines.append(f"### {metric} (mean +- std over seeds, ProGAN test split)\n")
        lines.append("| Model | " + " | ".join(CONDITION_LABELS[c] for c in conditions) + " |")
        lines.append("|---" * (len(conditions) + 1) + "|")
        for model, (label, _, _) in MODEL_STYLE.items():
            rows = metrics[metrics["model"] == model].set_index("degradation")
            if rows.empty:
                continue
            cells = []
            for condition in conditions:
                mean = rows.loc[condition, f"{metric}_mean"]
                std = rows.loc[condition, f"{metric}_std"]
                cells.append(f"{mean:.3f} +- {std:.3f}" if std > 0 else f"{mean:.3f}")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    seeds = metrics.groupby("model")["num_seeds"].max().to_dict()
    lines.append(f"Seeds per model: {seeds}. Ojha is the released checkpoint (one run, no std).")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_curves(metrics, out_path):
    x = range(len(CURVE_CONDITIONS))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, metric in zip(axes, ["AP", "acc@0.5"]):
        for model, (label, colour, style) in MODEL_STYLE.items():
            rows = metrics[metrics["model"] == model].set_index("degradation")
            if rows.empty:
                continue
            mean = rows.loc[CURVE_CONDITIONS, f"{metric}_mean"].to_numpy()
            std = rows.loc[CURVE_CONDITIONS, f"{metric}_std"].to_numpy()
            ax.plot(x, mean, style, color=colour, linewidth=2, marker="o", markersize=5, label=label)
            ax.fill_between(x, mean - std, mean + std, color=colour, alpha=0.15, linewidth=0)
        ax.set_xticks(list(x), [CONDITION_LABELS[c] for c in CURVE_CONDITIONS])
        ax.set_xlabel("JPEG quality of test images")
        ax.set_title(metric, loc="left", fontsize=11)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("score (higher is better)")
    axes[1].legend(frameon=False, fontsize=9, loc="lower left",
                   handlelength=4)  # long enough to tell dashed (A) from solid (B)
    fig.suptitle("Gate 1: detector performance vs JPEG compression "
                 "(ProGAN test, mean of 3 seeds, band = +-1 std)", fontsize=11)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Gate 1 table and JPEG curves.")
    parser.add_argument("--metrics", required=True, help="summary CSV from evaluate.py")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics(args.metrics)
    metrics = metrics[metrics["generator"] == "progan"] if "progan" in set(metrics["generator"]) else metrics
    write_table(metrics, out_dir / "gate1_table.md")
    plot_curves(metrics, out_dir / "gate1_jpeg_curves.png")
    print(f"Wrote {out_dir / 'gate1_table.md'} and {out_dir / 'gate1_jpeg_curves.png'}")


if __name__ == "__main__":
    main()
