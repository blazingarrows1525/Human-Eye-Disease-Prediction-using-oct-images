"""PyTorch Dataset and retinal-safe OCT augmentations.

Crucial anatomical constraint: NEVER apply vertical flips to retinal OCT B-scans,
as the ILM -> inner retina -> EZ -> RPE -> choroid axis is strictly oriented.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SpeckleNoise:
    """Subtle multiplicative speckle jitter simulating cross-device OCT variance."""

    def __init__(self, std: float = 0.03, p: float = 0.35) -> None:
        self.std = std
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < self.p:
            noise = torch.randn_like(tensor) * self.std
            return torch.clamp(tensor + tensor * noise, 0.0, 1.0)
        return tensor


def build_transforms(image_size: int, is_train: bool) -> transforms.Compose:
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size), antialias=True),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=7, translate=(0.04, 0.04), scale=(0.94, 1.06)),
                transforms.ColorJitter(brightness=0.15, contrast=0.2),
                transforms.ToTensor(),
                SpeckleNoise(std=0.03, p=0.35),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class OCTDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        df: pd.DataFrame,
        classes: Sequence[str],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.paths = [Path(p) for p in df["path"].tolist()]
        self.class_to_idx = {c.upper(): i for i, c in enumerate(classes)}
        self.labels = [self.class_to_idx[lbl.upper()] for lbl in df["label"].tolist()]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb)
        else:
            tensor = transforms.ToTensor()(rgb)
        return tensor, self.labels[idx]


def compute_class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def build_weighted_sampler(labels: Sequence[int], num_classes: int) -> WeightedRandomSampler:
    class_weights = compute_class_weights(labels, num_classes).numpy()
    sample_weights = [float(class_weights[lbl]) for lbl in labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )
