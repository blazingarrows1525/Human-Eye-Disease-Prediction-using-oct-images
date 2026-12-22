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
from torchvision.transforms import functional as TF

from ml.data.preprocessing import parse_hw, preprocess_oct_pil

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SpeckleNoise:
    """Subtle multiplicative speckle jitter simulating cross-device OCT variance."""

    def __init__(self, std: float = 0.04, p: float = 0.45) -> None:
        self.std = std
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < self.p:
            noise = torch.randn_like(tensor) * self.std
            return torch.clamp(tensor + tensor * noise, 0.0, 1.0)
        return tensor


class RandomGamma:
    """Mild gamma variation simulating scanner gain/attenuation differences."""

    def __init__(self, low: float = 0.8, high: float = 1.25, p: float = 0.45) -> None:
        self.low = low
        self.high = high
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if torch.rand(1).item() < self.p:
            gamma = float(torch.empty(1).uniform_(self.low, self.high).item())
            return TF.adjust_gamma(img, gamma=gamma)
        return img


def build_transforms(
    image_size: int | tuple[int, int] | list[int],
    is_train: bool,
    *,
    strong_aug: bool = True,
) -> transforms.Compose:
    _hw = parse_hw(image_size)
    if is_train:
        ops: list[object] = [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=6, translate=(0.04, 0.05), scale=(0.90, 1.08)),
        ]
        if strong_aug:
            ops.extend(
                [
                    RandomGamma(low=0.80, high=1.25, p=0.45),
                    transforms.ColorJitter(brightness=0.18, contrast=0.25),
                    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.9))], p=0.18),
                ]
            )
        else:
            ops.append(transforms.ColorJitter(brightness=0.15, contrast=0.2))
        ops.extend(
            [
                transforms.ToTensor(),
                SpeckleNoise(std=0.04 if strong_aug else 0.03, p=0.45 if strong_aug else 0.35),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        return transforms.Compose(ops)
    return transforms.Compose(
        [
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
        *,
        image_size: int | tuple[int, int] | list[int] = 256,
        preprocess_mode: str = "retinal_roi_letterbox",
    ) -> None:
        self.paths = [Path(p) for p in df["path"].tolist()]
        self.class_to_idx = {c.upper(): i for i, c in enumerate(classes)}
        self.labels = [self.class_to_idx[lbl.upper()] for lbl in df["label"].tolist()]
        self.transform = transform
        self.image_hw = parse_hw(image_size)
        self.preprocess_mode = preprocess_mode

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as img:
            prepared = preprocess_oct_pil(img, self.image_hw, mode=self.preprocess_mode)
        if self.transform is not None:
            tensor = self.transform(prepared)
        else:
            tensor = transforms.ToTensor()(prepared)
        return tensor, self.labels[idx]


def compute_class_weights(
    labels: Sequence[int],
    num_classes: int,
    class_names: Sequence[str] | None = None,
    boost_map: dict[str, float] | None = None,
) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    if class_names and boost_map:
        for idx, name in enumerate(class_names):
            factor = float(boost_map.get(name.upper(), 1.0))
            weights[idx] *= factor
    return torch.tensor(weights, dtype=torch.float32)


def build_weighted_sampler(
    labels: Sequence[int],
    num_classes: int,
    class_names: Sequence[str] | None = None,
    boost_map: dict[str, float] | None = None,
) -> WeightedRandomSampler:
    class_weights = compute_class_weights(labels, num_classes, class_names=class_names, boost_map=boost_map).numpy()
    sample_weights = [float(class_weights[lbl]) for lbl in labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )
