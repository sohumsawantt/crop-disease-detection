"""Dataset discovery, stratified splitting, transforms, and DataLoaders for the
PlantVillage crop-disease classification study."""
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data_raw" / "raw" / "color"
OUTPUTS = PROJECT_ROOT / "outputs"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224
SEED = 42


def discover_classes(root: Path = DATA_ROOT) -> dict:
    """Return {class_folder_name: image_count} for every class folder present."""
    counts = {}
    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir():
            continue
        n = sum(1 for f in class_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        counts[class_dir.name] = n
    return counts


def crop_prefix(class_name: str) -> str:
    return class_name.split("___")[0]


def summarize_by_crop(counts: dict) -> pd.DataFrame:
    rows = defaultdict(lambda: {"n_classes": 0, "n_images": 0})
    for cname, n in counts.items():
        crop = crop_prefix(cname)
        rows[crop]["n_classes"] += 1
        rows[crop]["n_images"] += n
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "crop"
    return df.sort_values("n_images", ascending=False)


def select_classes_for_crops(counts: dict, crops: list) -> dict:
    return {c: n for c, n in counts.items() if crop_prefix(c) in crops}


def list_images(class_dir: Path) -> list:
    return sorted(
        str(f) for f in class_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")
    )


def stratified_split(selected_classes: dict, root: Path = DATA_ROOT, seed: int = SEED):
    """80/10/10 stratified split. Returns dict split -> list[(path, label)], and class list."""
    class_names = sorted(selected_classes.keys())
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    rng = random.Random(seed)

    splits = {"train": [], "val": [], "test": []}
    split_counts = defaultdict(lambda: defaultdict(int))

    for cname in class_names:
        paths = list_images(root / cname)
        rng.shuffle(paths)
        n = len(paths)
        n_train = int(round(n * 0.8))
        n_val = int(round(n * 0.1))
        # remainder goes to test to make sure all images are used
        train_paths = paths[:n_train]
        val_paths = paths[n_train:n_train + n_val]
        test_paths = paths[n_train + n_val:]

        label = class_to_idx[cname]
        for p in train_paths:
            splits["train"].append((p, label))
        for p in val_paths:
            splits["val"].append((p, label))
        for p in test_paths:
            splits["test"].append((p, label))

        split_counts["train"][cname] = len(train_paths)
        split_counts["val"][cname] = len(val_paths)
        split_counts["test"][cname] = len(test_paths)

    df = pd.DataFrame(split_counts).fillna(0).astype(int)
    df["total"] = df.sum(axis=1)
    df = df.loc[class_names]
    return splits, class_names, class_to_idx, df


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


class LeafDataset(Dataset):
    def __init__(self, samples: list, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, path


def get_dataloaders(splits: dict, batch_size: int = 32, num_workers: int = 4):
    train_tf, eval_tf = get_transforms()
    train_ds = LeafDataset(splits["train"], transform=train_tf)
    val_ds = LeafDataset(splits["val"], transform=eval_tf)
    test_ds = LeafDataset(splits["test"], transform=eval_tf)

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                             num_workers=num_workers, pin_memory=True, drop_last=False),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True),
    }
    return loaders, (train_ds, val_ds, test_ds)


if __name__ == "__main__":
    counts = discover_classes()
    print(f"Discovered {len(counts)} class folders under {DATA_ROOT}")
    print(f"Total images: {sum(counts.values())}")
    print("\nPer-class counts:")
    for c, n in sorted(counts.items()):
        print(f"  {c}: {n}")
    print("\nPer-crop summary:")
    print(summarize_by_crop(counts))
