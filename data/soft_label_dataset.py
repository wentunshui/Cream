"""Dataset wrapper that replaces hard ImageFolder labels with soft labels
loaded from a JSON file (Temporal Label Smoothing)."""

import os
import json

from torch.utils.data import Dataset
from torchvision import datasets


class SoftLabelImageFolder(Dataset):
    """Wraps torchvision.ImageFolder, overriding integer class labels with
    float soft labels from a JSON mapping file.

    The JSON maps relative paths like "train/1/12345.jpg" -> 0.85.
    For images without a soft-label entry, falls back to hard label (0.0 or 0.9).
    """

    def __init__(self, root, transform, split, soft_labels_path):
        self.inner = datasets.ImageFolder(root, transform=transform)
        self.classes = self.inner.classes
        self.class_to_idx = self.inner.class_to_idx

        self.soft_labels = {}
        if os.path.isfile(soft_labels_path):
            with open(soft_labels_path, "r") as f:
                all_labels = json.load(f)
            prefix = f"{split}/"
            for key, val in all_labels.items():
                if key.startswith(prefix):
                    relative = key[len(prefix):]
                    self.soft_labels[relative] = float(val)

        self.targets = self.inner.targets

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, index):
        image, hard_label = self.inner[index]
        path = self.inner.imgs[index][0]

        parts = path.split(os.sep)
        relative = os.path.join(parts[-2], parts[-1])

        soft_label = self.soft_labels.get(relative, 0.9 if hard_label == 1 else 0.0)
        return image, soft_label
