"""Training loop with early stopping, LR scheduling, and automatic batch-size
back-off on CUDA OOM. Writes per-epoch metrics to outputs/training_log.txt and
returns training-curve data for plotting."""
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn

from data import get_dataloaders, OUTPUTS
from model import MODEL_BUILDERS, trainable_parameters


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_n += images.size(0)

    return total_loss / total_n, total_correct / total_n


def train_model(model_name: str, splits: dict, class_names: list, device,
                 batch_size: int = 32, max_epochs: int = 25, patience: int = 5,
                 lr: float = 1e-3, log_file=None, num_workers: int = 4):
    num_classes = len(class_names)

    def log(msg):
        print(msg)
        if log_file:
            log_file.write(msg + "\n")
            log_file.flush()

    bs = batch_size
    while True:
        try:
            loaders, _ = get_dataloaders(splits, batch_size=bs, num_workers=num_workers)
            model = MODEL_BUILDERS[model_name](num_classes).to(device)
            optimizer = torch.optim.Adam(trainable_parameters(model), lr=lr)
            criterion = nn.CrossEntropyLoss()
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=2)

            log(f"\n=== Training {model_name} (batch_size={bs}) ===")
            best_val_loss = float("inf")
            best_state = None
            epochs_no_improve = 0
            history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

            for epoch in range(1, max_epochs + 1):
                t0 = time.time()
                train_loss, train_acc = run_epoch(model, loaders["train"], criterion, optimizer, device, train=True)
                val_loss, val_acc = run_epoch(model, loaders["val"], criterion, optimizer, device, train=False)
                scheduler.step(val_loss)
                dt = time.time() - t0

                history["train_loss"].append(train_loss)
                history["train_acc"].append(train_acc)
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)

                current_lr = optimizer.param_groups[0]["lr"]
                log(f"[{model_name}] Epoch {epoch}/{max_epochs} "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                    f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
                    f"lr={current_lr:.2e} time={dt:.1f}s")

                if val_loss < best_val_loss - 1e-4:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(model.state_dict())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= patience:
                        log(f"[{model_name}] Early stopping at epoch {epoch} "
                            f"(no val_loss improvement for {patience} epochs)")
                        break

            model.load_state_dict(best_state)
            return model, history, bs

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 4:
                raise RuntimeError("CUDA OOM even at batch_size=4; cannot continue")
            bs = max(4, bs // 2)
            log(f"[{model_name}] CUDA OOM — reducing batch size to {bs} and retrying")
