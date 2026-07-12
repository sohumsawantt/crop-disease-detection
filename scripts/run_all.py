"""End-to-end pipeline: inspect data -> select crops -> split -> train
MobileNetV2 & ResNet-18 -> evaluate -> Grad-CAM -> write report artifacts.

Run with: venv/Scripts/python.exe scripts/run_all.py
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import (
    DATA_ROOT, OUTPUTS, discover_classes, summarize_by_crop,
    select_classes_for_crops, stratified_split,
)
from model import MODEL_BUILDERS
from train import train_model
from evaluate import (
    predict, compute_metrics, plot_confusion_matrix, measure_latency,
    checkpoint_size_mb, plot_training_curves,
)
from gradcam import select_samples_per_class, generate_gradcam_for_model, build_contact_sheet
from data import get_dataloaders

PLOTS = OUTPUTS / "plots"
CKPT = OUTPUTS / "checkpoints"
GRADCAM_DIR = OUTPUTS / "gradcam"
for d in (OUTPUTS, PLOTS, CKPT, GRADCAM_DIR):
    d.mkdir(parents=True, exist_ok=True)

import os
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"

CANDIDATE_CROPS = ["Tomato", "Corn_(maize)"]
BATCH_SIZE = 32
MAX_EPOCHS = 25
PATIENCE = 5
LR = 1e-3

if SMOKE_TEST:
    MAX_EPOCHS = 1
    PATIENCE = 1


def stage(msg):
    print(f"\n{'='*70}\n{msg}\n{'='*70}")


def main():
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stage("STAGE 1: Verify environment")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Device selected for training: {device}")

    stage("STAGE 2: Discover dataset classes and counts")
    all_counts = discover_classes()
    print(f"Total class folders found: {len(all_counts)}")
    print(f"Total images: {sum(all_counts.values())}")
    crop_summary = summarize_by_crop(all_counts)
    print("\nPer-crop summary (all 14 crops in PlantVillage):")
    print(crop_summary.to_string())

    stage("STAGE 3: Select crop subset for this feasibility study")
    potato_counts = select_classes_for_crops(all_counts, ["Potato"])
    print("Justification: Potato was considered but excluded — its 'healthy' class has "
          f"only {potato_counts.get('Potato___healthy', 'N/A')} images vs "
          f"{max(potato_counts.values())} for its largest class, a "
          f"{max(potato_counts.values())/potato_counts.get('Potato___healthy', 1):.1f}x internal "
          "imbalance ratio. Tomato (10 classes, min 373 images) and Corn (4 classes, min 513 "
          "images) both have more substantial minimum per-class counts, so they were selected "
          "as the 'richest, most balanced' subset available in this dataset.")
    selected_counts = select_classes_for_crops(all_counts, CANDIDATE_CROPS)
    print(f"Candidate crops: {CANDIDATE_CROPS}")
    print(f"Selected classes ({len(selected_counts)}):")
    for c, n in sorted(selected_counts.items()):
        print(f"  {c}: {n}")
    min_class = min(selected_counts.items(), key=lambda x: x[1])
    max_class = max(selected_counts.items(), key=lambda x: x[1])
    print(f"\nSmallest class: {min_class[0]} ({min_class[1]} images)")
    print(f"Largest class: {max_class[0]} ({max_class[1]} images)")
    imbalance_ratio = max_class[1] / min_class[1]
    print(f"Imbalance ratio (max/min): {imbalance_ratio:.2f}x")

    stage("STAGE 4: Stratified 80/10/10 split")
    splits, class_names, class_to_idx, split_df = stratified_split(selected_counts, DATA_ROOT)
    print(split_df.to_string())
    split_df.to_csv(OUTPUTS / "class_split_counts.csv")

    # flag small classes (heuristic: < 150 total images, or < 20% of median class size)
    totals = split_df["total"]
    median_total = totals.median()
    small_classes = totals[totals < 0.3 * median_total]
    flagged = {}
    for cname, total in small_classes.items():
        test_n = split_df.loc[cname, "test"]
        flagged[cname] = {"total": int(total), "test_support": int(test_n)}
        print(f"FLAG: '{cname}' has only {total} images total "
              f"(median class size = {median_total:.0f}); test-set support = {test_n}. "
              f"Metrics for this class may not be statistically meaningful.")

    with open(OUTPUTS / "small_class_flags.json", "w") as f:
        json.dump(flagged, f, indent=2)

    stage("STAGE 5: Class distribution plot")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 6))
    split_df[["train", "val", "test"]].plot(kind="bar", stacked=True, ax=ax)
    ax.set_ylabel("Image count")
    ax.set_title("Class distribution across train/val/test splits")
    plt.xticks(rotation=90, fontsize=7)
    plt.tight_layout()
    plt.savefig(PLOTS / "class_distribution.png", dpi=150)
    plt.close()
    print(f"Saved {PLOTS / 'class_distribution.png'}")

    stage("STAGE 6: Train models")
    log_path = OUTPUTS / "training_log.txt"
    results = {}
    with open(log_path, "w") as log_file:
        log_file.write(f"Training log — crop subset: {CANDIDATE_CROPS}\n")
        log_file.write(f"Classes ({len(class_names)}): {class_names}\n")
        log_file.write(f"Device: {device}\n")

        for model_name in ["mobilenet_v2", "resnet18"]:
            stage(f"Training {model_name}")
            model, history, used_bs = train_model(
                model_name, splits, class_names, device,
                batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                lr=LR, log_file=log_file, num_workers=4,
            )
            ckpt_path = CKPT / f"{model_name}_best.pth"
            torch.save(model.state_dict(), ckpt_path)
            plot_training_curves(history, model_name, PLOTS / f"{model_name}_training_curves.png")
            results[model_name] = {
                "model": model, "history": history, "ckpt_path": ckpt_path,
                "used_batch_size": used_bs,
            }
            print(f"Saved checkpoint: {ckpt_path}")

    stage("STAGE 7: Evaluate on test set")
    eval_results = {}
    for model_name, r in results.items():
        loaders, _ = get_dataloaders(splits, batch_size=BATCH_SIZE, num_workers=4)
        y_true, y_pred, paths = predict(r["model"], loaders["test"], device)
        overall, per_class = compute_metrics(y_true, y_pred, class_names)

        cm_path = PLOTS / f"{model_name}_confusion_matrix.png"
        plot_confusion_matrix(y_true, y_pred, class_names, cm_path,
                               title=f"Confusion Matrix — {model_name}")

        gpu_latency = measure_latency(r["model"], device) if device.type == "cuda" else None
        cpu_latency = measure_latency(r["model"], torch.device("cpu"))
        size_mb = checkpoint_size_mb(r["ckpt_path"])

        eval_results[model_name] = {
            "overall": overall,
            "per_class": per_class,
            "gpu_latency_ms": gpu_latency,
            "cpu_latency_ms": cpu_latency,
            "checkpoint_size_mb": size_mb,
            "y_true": y_true, "y_pred": y_pred, "paths": paths,
            "used_batch_size": r["used_batch_size"],
        }
        print(f"\n{model_name} test accuracy: {overall['accuracy']:.4f}, "
              f"macro-F1: {overall['f1_macro']:.4f}, "
              f"GPU latency: {gpu_latency:.2f}ms, CPU latency: {cpu_latency:.2f}ms, "
              f"checkpoint size: {size_mb:.2f}MB")

    stage("STAGE 8: Grad-CAM explainability")
    for model_name, r in results.items():
        er = eval_results[model_name]
        samples = select_samples_per_class(er["y_true"], er["y_pred"], er["paths"], class_names, n_per_class=4)
        save_dir = GRADCAM_DIR / model_name
        overlays = generate_gradcam_for_model(r["model"], model_name, samples, device, save_dir)
        build_contact_sheet(overlays, PLOTS / f"{model_name}_gradcam_contact_sheet.png", model_name)
        print(f"Grad-CAM overlays saved to {save_dir}")

    stage("STAGE 9: Save results JSON for report generation")
    serializable = {}
    for model_name, er in eval_results.items():
        serializable[model_name] = {
            "overall": er["overall"],
            "per_class": er["per_class"],
            "gpu_latency_ms": er["gpu_latency_ms"],
            "cpu_latency_ms": er["cpu_latency_ms"],
            "checkpoint_size_mb": er["checkpoint_size_mb"],
            "used_batch_size": er["used_batch_size"],
        }
    with open(OUTPUTS / "eval_results.json", "w") as f:
        json.dump(serializable, f, indent=2)

    with open(OUTPUTS / "run_metadata.json", "w") as f:
        json.dump({
            "candidate_crops": CANDIDATE_CROPS,
            "class_names": class_names,
            "num_classes": len(class_names),
            "total_time_sec": time.time() - t_start,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }, f, indent=2)

    stage(f"DONE — total pipeline time: {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
