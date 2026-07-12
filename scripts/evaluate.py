"""Test-set evaluation: accuracy/precision/recall/F1 (overall + per-class),
confusion matrix, inference latency (GPU + CPU), and checkpoint size."""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    y_true, y_pred, paths = [], [], []
    for images, labels, batch_paths in loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(labels.numpy().tolist())
        paths.extend(batch_paths)
    return np.array(y_true), np.array(y_pred), paths


def compute_metrics(y_true, y_pred, class_names):
    acc = accuracy_score(y_true, y_pred)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    precision_pc, recall_pc, f1_pc, support_pc = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0)

    per_class = []
    for i, cname in enumerate(class_names):
        per_class.append({
            "class": cname,
            "precision": precision_pc[i],
            "recall": recall_pc[i],
            "f1": f1_pc[i],
            "support": int(support_pc[i]),
        })

    overall = {
        "accuracy": acc,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "n_test_samples": len(y_true),
    }
    return overall, per_class


def plot_confusion_matrix(y_true, y_pred, class_names, save_path, title):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    short_names = [c.replace("___", "\n") for c in class_names]
    n = len(class_names)
    fig_size = max(8, n * 0.55)
    plt.figure(figsize=(fig_size, fig_size))
    sns.heatmap(cm, annot=(n <= 15), fmt="d", cmap="Blues",
                xticklabels=short_names, yticklabels=short_names, cbar=True)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return cm


def measure_latency(model, device, n_runs: int = 100, warmup: int = 10):
    model.eval()
    model = model.to(device)
    dummy = torch.randn(1, 3, 224, 224, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(n_runs):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        end = time.perf_counter()

    ms_per_image = (end - start) / n_runs * 1000
    return ms_per_image


def checkpoint_size_mb(path):
    return Path(path).stat().st_size / (1024 * 1024)


def plot_training_curves(history, model_name, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{model_name} — Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"{model_name} — Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
