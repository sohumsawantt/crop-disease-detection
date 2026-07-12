# Crop Disease Classification — Transfer Learning Feasibility Study

A local, GPU-trained feasibility study comparing MobileNetV2 and ResNet-18 (linear-probe
transfer learning) on a 14-class subset (Tomato + Corn) of the PlantVillage leaf-disease
dataset. Built to run end-to-end on a single NVIDIA RTX 4050 laptop GPU (6GB VRAM).

See [`outputs/report.md`](outputs/report.md) for the full write-up: dataset justification,
class distribution, training config, comparative results, confusion matrices, Grad-CAM
discussion, and caveats on small/imbalanced classes.

## Project structure

```
scripts/
  data.py       # dataset discovery, stratified 80/10/10 split, transforms, DataLoaders
  model.py      # MobileNetV2 / ResNet-18 linear-probe builders
  train.py      # training loop, early stopping, OOM-safe batch-size back-off
  evaluate.py   # metrics, confusion matrix, latency benchmarking
  gradcam.py    # Grad-CAM overlays + per-model contact sheets
  run_all.py    # orchestrates the full pipeline end-to-end
outputs/        # all generated artifacts (checkpoints, plots, logs, report.md)
data_raw/       # PlantVillage color images (git-cloned, not committed — see below)
```

## Environment setup (Windows, PowerShell or Git Bash)

```bash
python -m venv venv
venv/Scripts/python.exe -m pip install --upgrade pip
venv/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
venv/Scripts/python.exe -m pip install -r requirements.txt
```

Verify the GPU is detected:

```bash
venv/Scripts/python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

This project was built and run against `torch==2.5.1+cu121` on an RTX 4050 Laptop GPU
(driver reporting CUDA 12.1 runtime compatibility).

## Dataset

**Source:** PlantVillage dataset, colored image split, from the original public release
accompanying Mohanty, Hughes & Salathé, *"Using Deep Learning for Image-Based Plant
Disease Detection"*, Frontiers in Plant Science, 2016.
GitHub: https://github.com/spMohanty/PlantVillage-Dataset (`raw/color` directory, 38
classes, 14 crop species, 54,305 images total). This is the same dataset distributed on
Kaggle as "PlantVillage Dataset" / "New Plant Diseases Dataset" mirrors; the GitHub
source was used directly here because it requires no account/API-key authentication,
unlike `kagglehub`, which needs a Kaggle account and API token that were not available
in this environment.

Downloaded via a sparse git checkout (color images only, ~955MB):

```bash
mkdir data_raw && cd data_raw
git init
git remote add origin https://github.com/spMohanty/PlantVillage-Dataset.git
git config core.sparseCheckout true
echo "raw/color/*" > .git/info/sparse-checkout
git pull --depth=1 origin master
```

This project uses a **14-class subset** (Tomato: 10 classes, Corn: 4 classes) rather
than all 38 classes — see `outputs/report.md` for the data-driven justification
(Potato was considered and excluded due to a 6.6x internal class imbalance from its
152-image "healthy" class).

## Running the pipeline

```bash
venv/Scripts/python.exe scripts/run_all.py
```

This runs, in order: dataset inspection -> crop/class selection -> stratified split ->
training (MobileNetV2, then ResNet-18, each up to 25 epochs with early stopping) ->
test-set evaluation -> Grad-CAM generation -> writing all artifacts to `outputs/`.

Set `SMOKE_TEST=1` as an environment variable to run a fast 1-epoch sanity check of the
whole pipeline before committing to a full run.

## Outputs

- `outputs/training_log.txt` — full per-epoch loss/accuracy log, both models
- `outputs/report.md` — the full written report
- `outputs/checkpoints/*.pth` — best model weights (by validation loss)
- `outputs/plots/*.png` — training curves, confusion matrices, class distribution,
  Grad-CAM contact sheets
- `outputs/gradcam/<model>/*.png` — individual Grad-CAM overlays per test image
- `outputs/eval_results.json`, `outputs/class_split_counts.csv`,
  `outputs/small_class_flags.json`, `outputs/run_metadata.json` — machine-readable
  results backing the report

## Caveats

This is a feasibility study, not a production model. Classes are imbalanced (up to
~14x between the largest and smallest class); the smallest class (Tomato mosaic virus,
373 images, ~38 test images) has correspondingly low statistical confidence in its
per-class metrics. See `outputs/report.md` for full discussion.
