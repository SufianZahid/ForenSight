# Running the model code on Kaggle (Sufian, Gate 1)

Goal today: (1) check that our feature pipeline + Ojha's weights reproduce
Ojha's ProGAN result (AP close to 100%), and (2) train a first Model A.
Everything runs on Kaggle's free GPU; nothing big is downloaded to the laptop.

## One-time setup (15 min)
1. Create an account at <https://www.kaggle.com> and **verify your phone number**
   (Settings â†’ Phone verification). Without it you get no GPU and no internet.
2. On GitHub create a **read-only token** for the private repo:
   GitHub â†’ Settings â†’ Developer settings â†’ Fine-grained tokens â†’ Generate:
   repository access *Only ForenSight*, permission *Contents: Read-only*.
3. In a Kaggle notebook: **Add-ons â†’ Secrets â†’ Add** with name `GITHUB_TOKEN`
   and the token as value. Never paste the token into a cell or print it.

## The notebook
New Notebook â†’ right panel: **Accelerator: GPU T4 x2**, **Internet: on**.
Paste each block into its own cell and run.

```python
# 1. Get our code (private repo) and the one extra library
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone -q https://{token}@github.com/SufianZahid/ForenSight.git
!pip install -q open_clip_torch
%cd ForenSight
```

```python
# 2. Data: ProGAN val (our small train set) and ProGAN test, plus Ojha's weights
!mkdir -p /kaggle/working/raw /kaggle/working/weights
!wget -q -P /kaggle/working/raw https://huggingface.co/datasets/sywang/CNNDetection/resolve/main/progan_val.zip
!wget -q -P /kaggle/working/raw https://huggingface.co/datasets/sywang/CNNDetection/resolve/main/progan_testset.zip
!cd /kaggle/working/raw && unzip -q progan_val.zip && unzip -q progan_testset.zip && rm *.zip
!wget -q -O /kaggle/working/weights/fc_weights.pth https://github.com/WisconsinAIVision/UniversalFakeDetect/raw/main/pretrained_weights/fc_weights.pth
!ls /kaggle/working/raw      # note the two folder names for the next cell
```

```python
# 3. Manifests (1000 real + 1000 fake each, to keep the first run quick)
RAW = "/kaggle/working/raw"
VAL_FOLDER, TEST_FOLDER = "progan_val", "progan_test"   # <- change if ls showed other names
!python src/data_pipeline/make_manifest.py --data-root {RAW} --folder {VAL_FOLDER}  --generator progan --source cnndetection --split train --max-per-class 1000 --out manifests/progan_train.csv
!python src/data_pipeline/make_manifest.py --data-root {RAW} --folder {TEST_FOLDER} --generator progan --source cnndetection --split test  --max-per-class 1000 --out manifests/progan_test.csv
```

```python
# 4. CLIP features (the only slow step, a few minutes per 2000 images)
!python src/models/extract_features.py --manifest manifests/progan_train.csv --data-root {RAW} --out /kaggle/working/features/progan_train.npz
!python src/models/extract_features.py --manifest manifests/progan_test.csv  --data-root {RAW} --out /kaggle/working/features/progan_test.npz
```

```python
# 5. CHECK: Ojha baseline on ProGAN test. Expect AP close to 1.0 (paper: ~100%).
#    If it is far lower, stop and investigate before anything else.
!python src/models/predict.py --features /kaggle/working/features/progan_test.npz --ojha-weights /kaggle/working/weights/fc_weights.pth --name ojha --out /kaggle/working/scores/ojha_progan_test.csv
```

```python
# 6. First Model A (3 seeds) and its scores on the same test set
for seed in [0, 1, 2]:
    !python src/models/train_head.py --features /kaggle/working/features/progan_train.npz --degradations clean --seed {seed} --out /kaggle/working/checkpoints/model_a_seed{seed}.pt
    !python src/models/predict.py --features /kaggle/working/features/progan_test.npz --checkpoint /kaggle/working/checkpoints/model_a_seed{seed}.pt --name model_a_seed{seed} --out /kaggle/working/scores/model_a_seed{seed}_progan_test.csv
```

Finally click **Save Version â†’ Save & Run All** so `/kaggle/working` (features,
checkpoints, scores) is kept. Send the `scores/*.csv` files to Kinza.

## Notes
- This first run is **not format-matched** yet: it only tests the code. The
  real Gate 1 run uses Mohsin's format-matched + JPEG-degraded data (tomorrow).
- The ProGAN *val* folder is used as our *training* data; we never touch
  ProGAN *test* for training.
