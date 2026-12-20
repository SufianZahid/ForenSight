"""Build notebooks/gate1_train_eval.ipynb with the repo scripts embedded.

The repo is private, so Kaggle cannot clone it: the notebook carries copies of
src/models/*.py and src/evaluation/evaluate.py as %%writefile cells.
Edit those scripts, then rebuild:
    python tools/make_gate1_notebook.py
"""
import json
from pathlib import Path

repo = Path(__file__).resolve().parent.parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip()}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.strip()}


def embed(rel_path):
    body = (repo / rel_path).read_text(encoding="utf-8")
    return code(f"%%writefile code/{Path(rel_path).name}\n{body}")


cells = [
    md("""
# ForenSight Gate 1: Ojha baseline vs Model A vs Model B over JPEG levels

Runs on Kaggle (**GPU T4 or P100, Internet on**). Add the dataset
`forensight-gate1-v0` as input. Then **Save Version > Save & Run All**.

Steps: CLIP ViT-L/14 features once -> Ojha head -> Model A (clean, seeds 0-2)
-> Model B (clean + JPEG 90/75/60/40, seeds 0-2) -> ResNet-50 A and B (non-CLIP,
seeds 0-2) -> metrics table. Total roughly 1-1.5 h on a T4.
Everything ends up in `/kaggle/working/forensight_models/`; turn the
Output into the Kaggle dataset `forensight-models-v0`.

The `%%writefile` cells are copies of `src/models/*.py` and
`src/evaluation/evaluate.py` from the repo (made by a build script); edit the repo, not these cells.
"""),
    code("""
# 1. Locate the dataset, install OpenCLIP, check the GPU, get the Ojha weights
import glob, os, subprocess
import pandas as pd
from pathlib import Path
manifests = glob.glob("/kaggle/input/**/forensight/manifest.csv", recursive=True)
assert len(manifests) == 1, f"attach forensight-gate1-v0, found {manifests}"
MANIFEST = manifests[0]
# Kaggle unzips images.zip into a folder named "images", which can add one extra
# "images/" level. Use whichever folder makes the manifest paths resolve.
first_path = pd.read_csv(MANIFEST)["path"].iloc[0]
candidates = [os.path.dirname(MANIFEST), os.path.join(os.path.dirname(MANIFEST), "images")]
DATA_ROOT = next((c for c in candidates if os.path.exists(os.path.join(c, first_path))), None)
assert DATA_ROOT, f"cannot find {first_path} under {candidates}"
OUT = "/kaggle/working/forensight_models"
SEEDS = [0, 1, 2]
for folder in ["code", f"{OUT}/logs", f"{OUT}/scores", f"{OUT}/checkpoints", f"{OUT}/features"]:
    os.makedirs(folder, exist_ok=True)
print("manifest:", MANIFEST, "| data root:", DATA_ROOT)
os.environ["PYTHONUNBUFFERED"] = "1"  # show script progress live instead of at the end


# Run a shell command, show and save its output, and STOP the notebook if it fails.
def run(command, log_name):
    log_path = f"{OUT}/logs/{log_name}.log"
    with open(log_path, "w") as log, subprocess.Popen(command, shell=True, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        for line in process.stdout:
            print(line, end="")
            log.write(line)
    if process.returncode != 0:
        raise RuntimeError(f"{log_name} failed (exit code {process.returncode}), see {log_path}")


!pip install -q open_clip_torch
!wget -q -O {OUT}/fc_weights.pth https://github.com/WisconsinAIVision/UniversalFakeDetect/raw/main/pretrained_weights/fc_weights.pth
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
    embed("src/models/heads.py"),
    embed("src/models/extract_features.py"),
    embed("src/models/predict.py"),
    embed("src/models/train_head.py"),
    embed("src/models/train_resnet.py"),
    embed("src/evaluation/evaluate.py"),
    code("""
# 2. CLIP features for all 24k images (the only slow step, roughly 15-25 min)
FEATURES = f"{OUT}/features/gate1.npz"
run(f"python code/extract_features.py --manifest {MANIFEST} --data-root {DATA_ROOT} --out {FEATURES} --workers 4",
    "extract_features")
"""),
    code("""
# 3. Ojha et al. baseline (pretrained head, unchanged)
run(f"python code/predict.py --features {FEATURES} --ojha-weights {OUT}/fc_weights.pth --name ojha --out {OUT}/scores/ojha.csv",
    "predict_ojha")
"""),
    code("""
# 4. Model A (clean only) and Model B (clean + JPEG levels), 3 seeds each
MODELS = {"model_a": "clean", "model_b": "clean,jpeg90,jpeg75,jpeg60,jpeg40"}
for model, degradations in MODELS.items():
    for seed in SEEDS:
        name = f"{model}_seed{seed}"
        ckpt = f"{OUT}/checkpoints/{name}.pt"
        run(f"python code/train_head.py --features {FEATURES} --degradations {degradations} --seed {seed} --out {ckpt}",
            f"train_{name}")
        run(f"python code/predict.py --features {FEATURES} --checkpoint {ckpt} --name {name} --out {OUT}/scores/{name}.csv",
            f"predict_{name}")
"""),
    code("""
# 4b. Non-CLIP baseline: ResNet-50 fine-tuned end to end (A = clean, B = clean + JPEG), 3 seeds each
#     About 1-2 min per epoch for B on a T4; whole cell roughly 30-40 min.
for model, degradations in MODELS.items():
    for seed in SEEDS:
        name = model.replace("model", "resnet") + f"_seed{seed}"
        run(f"python code/train_resnet.py --manifest {MANIFEST} --data-root {DATA_ROOT} --degradations {degradations} "
            f"--seed {seed} --name {name} --out-dir {OUT}", f"train_{name}")
"""),
    code("""
# 5. Metrics on the TEST split (AP, AUC, acc@0.5, real/fake acc, best-threshold acc)
run(f'python code/evaluate.py --scores "{OUT}/scores/*.csv" --split test --out {OUT}/gate1_metrics.csv', "evaluate")
"""),
    code("""
# 6. Readable results table (mean ± std over seeds)
summary = pd.read_csv(f"{OUT}/gate1_metrics.csv")
order = ["unmatched", "clean", "jpeg90", "jpeg75", "jpeg60", "jpeg40"]
lines = []
for metric in ["AP", "AUC", "acc@0.5", "best_acc"]:
    cell = summary.apply(lambda r: f"{r[metric + '_mean']:.3f} ± {r[metric + '_std']:.3f}", axis=1)
    table = summary.assign(cell=cell).pivot(index="model", columns="degradation", values="cell")
    lines += [f"### {metric} (test, ProGAN)", table[[c for c in order if c in table]].to_string(), ""]
Path(f"{OUT}/gate1_results.txt").write_text("\\n".join(lines))
print("\\n".join(lines))
"""),
    code("""
# 7. Versions for the run log, then list what will become the dataset
import json, platform, torch, PIL, sklearn, open_clip
versions = {"python": platform.python_version(), "torch": torch.__version__,
            "open_clip": open_clip.__version__, "torchvision": __import__("torchvision").__version__, "pillow": PIL.__version__,
            "sklearn": sklearn.__version__, "gpu": torch.cuda.get_device_name(0),
            "dataset": "sufianzahid/forensight-gate1-v0 (version 1)", "seeds": SEEDS}
Path(f"{OUT}/run_info.json").write_text(json.dumps(versions, indent=2))
!rm -rf code
!find {OUT} -type f | sort; du -sh {OUT}
"""),
]

notebook = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
            "language": "python"}, "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}
out = repo / "notebooks" / "gate1_train_eval.ipynb"
out.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print("wrote", out)
