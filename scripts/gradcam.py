"""Grad-CAM explainability: per-class overlays (including misclassified examples
where they exist) plus a contact-sheet grid per model."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms

from data import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
from model import get_last_conv_layer


def select_samples_per_class(y_true, y_pred, paths, class_names, n_per_class=4):
    """For each class, pick up to n_per_class test samples, prioritizing at
    least one misclassified example if one exists for that class."""
    samples = {}
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    paths = np.array(paths)

    for idx, cname in enumerate(class_names):
        class_mask = y_true == idx
        class_indices = np.where(class_mask)[0]
        if len(class_indices) == 0:
            samples[cname] = []
            continue

        misclassified = [i for i in class_indices if y_pred[i] != y_true[i]]
        correct = [i for i in class_indices if y_pred[i] == y_true[i]]

        chosen = []
        if misclassified:
            chosen.append(misclassified[0])
        remaining_slots = n_per_class - len(chosen)
        chosen.extend(correct[:remaining_slots])
        chosen = chosen[:n_per_class]

        samples[cname] = [
            {
                "path": str(paths[i]),
                "true": class_names[y_true[i]],
                "pred": class_names[y_pred[i]],
                "correct": bool(y_pred[i] == y_true[i]),
            }
            for i in chosen
        ]
    return samples


def _load_rgb_224(path):
    img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    rgb_float = np.array(img).astype(np.float32) / 255.0
    return img, rgb_float


def _normalize_tensor(rgb_float):
    tf = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    tensor = torch.from_numpy(rgb_float).permute(2, 0, 1)
    return tf(tensor).unsqueeze(0)


def generate_gradcam_for_model(model, model_name, samples_by_class, device, save_dir: Path):
    save_dir.mkdir(parents=True, exist_ok=True)
    target_layer = get_last_conv_layer(model, model_name)
    cam = GradCAM(model=model, target_layers=[target_layer])

    overlay_paths_by_class = {}

    for cname, samples in samples_by_class.items():
        overlay_paths = []
        safe_cname = cname.replace("/", "_")
        for i, s in enumerate(samples):
            _, rgb_float = _load_rgb_224(s["path"])
            input_tensor = _normalize_tensor(rgb_float).to(device)
            input_tensor.requires_grad_(True)

            grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0]
            overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

            tag = "CORRECT" if s["correct"] else "MISCLASSIFIED"
            fname = f"{safe_cname}__{i}__{tag}.png"
            out_path = save_dir / fname

            fig, ax = plt.subplots(figsize=(3, 3.4))
            ax.imshow(overlay)
            ax.axis("off")
            title = f"true={s['true']}\npred={s['pred']}"
            ax.set_title(title, fontsize=6, color=("green" if s["correct"] else "red"))
            plt.tight_layout()
            plt.savefig(out_path, dpi=150)
            plt.close(fig)

            overlay_paths.append({"path": out_path, "meta": s})
        overlay_paths_by_class[cname] = overlay_paths

    return overlay_paths_by_class


def build_contact_sheet(overlay_paths_by_class: dict, save_path: Path, model_name: str):
    all_items = []
    for cname, items in overlay_paths_by_class.items():
        for item in items:
            all_items.append((cname, item))

    if not all_items:
        return

    n = len(all_items)
    n_cols = min(6, n)
    n_rows = math.ceil(n / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.6, n_rows * 2.9))
    axes = np.array(axes).reshape(n_rows, n_cols)

    for idx in range(n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        ax = axes[r, c]
        ax.axis("off")
        if idx >= n:
            continue
        cname, item = all_items[idx]
        img = Image.open(item["path"])
        ax.imshow(img)

    plt.suptitle(f"Grad-CAM contact sheet — {model_name}", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
