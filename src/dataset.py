

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

IMG_SIZE = 128
CLASS_NAMES = ["with_mask", "without_mask"]


def _load_image_paths_and_labels(data_dir: str, verbose: bool = True):
    paths, labels = [], []

    for label_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(
                f"Expected folder not found: {class_dir}\n"
                f"Make sure your dataset follows: data/with_mask/, data/without_mask/"
            )

        file_names = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if verbose:
            print(f"[INFO] Found {len(file_names)} images in '{class_name}'")

        for fname in file_names:
            paths.append(os.path.join(class_dir, fname))
            labels.append(label_idx)

    if not paths:
        raise RuntimeError("No images found. Check your dataset path and contents.")

    return paths, labels


class MaskDataset(Dataset):
    """A PyTorch Dataset that reads image paths lazily (memory-friendly)."""

    def __init__(self, image_paths, labels, img_size: int = IMG_SIZE):
        self.image_paths = image_paths
        self.labels = labels
        self.img_size = img_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = img.astype("float32") / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW for PyTorch
        label = self.labels[idx]
        return torch.tensor(img, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


def get_datasets(data_dir: str, val_size: float = 0.2, random_state: int = 42):
    """Returns (train_dataset, val_dataset) with a stratified split (scikit-learn)."""
    paths, labels = _load_image_paths_and_labels(data_dir)

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths, labels, test_size=val_size, random_state=random_state, stratify=labels
    )

    print(f"[INFO] Train samples: {len(train_paths)} | Val samples: {len(val_paths)}")

    train_ds = MaskDataset(train_paths, train_labels)
    val_ds = MaskDataset(val_paths, val_labels)
    return train_ds, val_ds