import os
import json

import torch
from torch.utils.data import Dataset
from torchvision import datasets


class EgoImageFolder(Dataset):
    """ImageFolder-compatible dataset that also returns per-sample ego features.

    Each __getitem__ returns (image, ego_feature_tensor, label).
    The ego features are loaded from a JSON file mapping
    "{split}/{class}/{filename}" -> [float, ...].
    """

    def __init__(self, root, transform, split, ego_features_path, ego_feature_dim):
        self.inner = datasets.ImageFolder(root, transform=transform)
        self.classes = self.inner.classes
        self.targets = self.inner.targets
        self.class_to_idx = self.inner.class_to_idx
        self.samples = self.inner.samples
        self.ego_feature_dim = ego_feature_dim

        self.ego_features = {}
        if os.path.isfile(ego_features_path):
            with open(ego_features_path, "r") as f:
                all_ego = json.load(f)
            for key, vec in all_ego.items():
                if key.startswith(split + "/"):
                    self.ego_features[key] = vec

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, index):
        image, label = self.inner[index]
        path = self.inner.samples[index][0]

        parts = path.replace("\\", "/").split("/")
        relative_key = "/".join(parts[-3:])

        if relative_key in self.ego_features:
            ego_vec = self.ego_features[relative_key]
            ego_tensor = torch.tensor(ego_vec, dtype=torch.float32)
        else:
            ego_tensor = torch.zeros(self.ego_feature_dim, dtype=torch.float32)

        return image, ego_tensor, label
