"""Build a manifest CSV from folders that use the CNNDetection layout.

Any image under a folder named 0_real gets label 0, under 1_fake label 1.
Example layout: progan_test/airplane/0_real/xxx.png, progan_test/airplane/1_fake/yyy.png

    python src/data_pipeline/make_manifest.py --data-root /kaggle/input/forensight-raw \
        --folder progan_test --generator progan --source cnndetection --split test \
        --out manifests/progan_test.csv

Columns: path,label,generator,source,split,degradation
(paths are relative to --data-root; degradation is "clean" for original files)
"""

import argparse
from pathlib import Path

import pandas as pd

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
LABEL_FOLDERS = {"0_real": 0, "1_fake": 1}


def find_label(path):
    for part in path.parts:
        if part in LABEL_FOLDERS:
            return LABEL_FOLDERS[part]
    return None


def main():
    parser = argparse.ArgumentParser(description="Build a manifest CSV from 0_real/1_fake folders.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--folder", required=True, help="sub-folder of data-root to scan")
    parser.add_argument("--generator", required=True)
    parser.add_argument("--source", required=True, help="dataset name, e.g. cnndetection")
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--degradation", default="clean")
    parser.add_argument("--max-per-class", type=int, default=None, help="optional cap for small runs")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    root = Path(args.data_root)
    rows = []
    for path in sorted((root / args.folder).rglob("*")):
        label = find_label(path.relative_to(root))
        if path.suffix.lower() in IMAGE_EXTENSIONS and label is not None:
            rows.append({"path": path.relative_to(root).as_posix(), "label": label,
                         "generator": args.generator, "source": args.source,
                         "split": args.split, "degradation": args.degradation})
    manifest = pd.DataFrame(rows)
    if manifest.empty:
        raise SystemExit("No images found under 0_real/1_fake folders.")

    if args.max_per_class:
        # Fixed random_state so the same subset is picked every time.
        manifest = (manifest.groupby("label", group_keys=False)
                    .apply(lambda group: group.sample(min(len(group), args.max_per_class), random_state=0)))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out, index=False)
    print(f"Wrote {len(manifest)} rows to {args.out} "
          f"({(manifest['label'] == 0).sum()} real, {(manifest['label'] == 1).sum()} fake)")


if __name__ == "__main__":
    main()
