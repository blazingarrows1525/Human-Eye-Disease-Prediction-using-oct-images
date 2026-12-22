"""PyTorch Dataset and retinal-safe OCT augmentations.

Crucial anatomical constraint: NEVER apply vertical flips to retinal OCT B-scans,
as the ILM -> inner retina -> EZ -> RPE -> choroid axis is strictly oriented.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageOps
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import functional as TF

from ml.data import OTHER_DISEASE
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


Draw = Callable[[], float]  # the next random number in [0, 1)


def _between(draw: Draw, low: float, high: float) -> float:
    return low + (high - low) * draw()


class RandomUploadVariation:
    """Vary a raw scan the way real uploads differ: field, curvature, zoom, squash, inversion, frame, compression.

    Runs before the shared ROI crop, so training sees whatever that crop does to an awkward upload. Draws only from
    torch's RNG, which PyTorch seeds differently in every loader worker, or from the generator it is given.
    """

    def __init__(self, p: float = 0.75) -> None:
        self.p = p

    def __call__(self, image: Image.Image, generator: torch.Generator | None = None) -> Image.Image:
        def draw() -> float:
            return torch.rand(1, generator=generator).item()

        if draw() >= self.p:
            return image
        image = image.convert("L")
        for chance, step in (
            (0.35, self._widen_field),
            (0.30, self._bend),
            (0.35, self._zoom),
            (0.45, self._squash),
            (0.12, self._invert),
            (0.25, self._frame),
            (0.45, self._recompress),
        ):
            if draw() < chance:
                image = step(image, draw)
        return image.convert("RGB")

    @staticmethod
    def _invert(image: Image.Image, _draw: Draw) -> Image.Image:
        return ImageOps.invert(image)

    @staticmethod
    def _widen_field(image: Image.Image, draw: Draw) -> Image.Image:
        """Mirror the scan sideways: wide-field scanners show the same layers much thinner once fitted to the model."""
        gray = np.asarray(image)
        extra = round(gray.shape[1] * _between(draw, 0.3, 1.2))
        left = round(extra * draw())
        return Image.fromarray(np.pad(gray, ((0, 0), (left, extra - left)), mode="symmetric"))

    @staticmethod
    def _bend(image: Image.Image, draw: Draw) -> Image.Image:
        """Bow the layers along the scan, as a long scan across a curved eye does."""
        gray = np.asarray(image)
        h, w = gray.shape
        x = np.linspace(-1.0, 1.0, w) - _between(draw, -0.3, 0.3)
        lift = np.rint(h * _between(draw, -0.08, 0.18) * x**2).astype(np.int64)
        rows = np.clip(np.arange(h)[:, None] + lift[None, :], 0, h - 1)
        return Image.fromarray(np.take_along_axis(gray, rows, axis=0))

    @staticmethod
    def _zoom(image: Image.Image, draw: Draw) -> Image.Image:
        """Crop sideways, and trim only the empty rows above and below the bright retinal band."""
        gray = np.asarray(image, dtype=np.float32)
        h, w = gray.shape
        profile = np.convolve(np.percentile(gray, 90, axis=1), np.ones(9) / 9, mode="same")
        floor = np.percentile(profile, 10)
        band = np.flatnonzero(profile > floor + 0.3 * (profile.max() - floor))
        margin = round(0.06 * h)
        top = round(max(0, band[0] - margin) * draw())
        bottom = h - round(max(0, h - band[-1] - 1 - margin) * draw())
        width = round(w * _between(draw, 0.6, 1.0))
        left = round((w - width) * draw())
        return image.crop((left, top, left + width, bottom))

    @staticmethod
    def _squash(image: Image.Image, draw: Draw) -> Image.Image:
        factor = math.exp(_between(draw, math.log(0.6), math.log(2.0)))
        w, h = image.size
        return image.resize((max(64, round(w * min(1.0, factor))), max(64, round(h / max(1.0, factor)))))

    @staticmethod
    def _frame(image: Image.Image, draw: Draw) -> Image.Image:
        """Surround the scan with a flat viewer window and print a label on it."""
        w, h = image.size
        left, right = (max(4, round(w * _between(draw, 0.01, 0.10))) for _ in range(2))
        top, bottom = (max(4, round(h * _between(draw, 0.01, 0.12))) for _ in range(2))
        shade = (0, 30, 128, 240, 255)[int(5 * draw())]
        framed = Image.new("L", (w + left + right, h + top + bottom), shade)
        framed.paste(image, (left, top))
        ink = 255 if shade < 100 else 0
        ImageDraw.Draw(framed).text((left + 6, top + 4), f"OD {int(100 * draw())}/100", fill=ink)
        return framed

    @staticmethod
    def _recompress(image: Image.Image, draw: Draw) -> Image.Image:
        scale = _between(draw, 0.35, 1.0)
        small = image.resize((max(64, round(image.width * scale)), max(64, round(image.height * scale))))
        buffer = BytesIO()
        small.save(buffer, format="JPEG", quality=round(_between(draw, 20, 90)))
        return Image.open(buffer).convert("L")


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


@lru_cache(maxsize=1)
def _readers() -> ThreadPoolExecutor:
    """One lasting pool per process. PyTorch starts helper threads for every new thread that uses it and never ends
    them, so short-lived readers, or readers allowed more than one PyTorch thread, eat memory until training dies."""
    return ThreadPoolExecutor(min(8, os.cpu_count() or 1), initializer=torch.set_num_threads, initargs=(1,))


class OCTDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        df: pd.DataFrame,
        classes: Sequence[str],
        transform: transforms.Compose | None = None,
        *,
        image_size: int | tuple[int, int] | list[int] = 256,
        preprocess_mode: str = "retinal_roi_letterbox",
        upload_variation: Callable[..., Image.Image] | None = None,
        fixed_copies: bool = False,
    ) -> None:
        self.paths = [Path(p) for p in df["path"].tolist()]
        self.class_to_idx = {c.upper(): i for i, c in enumerate([*classes, OTHER_DISEASE])}
        self.labels = [self.class_to_idx[lbl.upper()] for lbl in df["label"].tolist()]
        self.transform = transform
        self.image_hw = parse_hw(image_size)
        self.preprocess_mode = preprocess_mode
        self.upload_variation = upload_variation
        self.fixed_copies = fixed_copies  # leave the scans clean and append one repeatable varied copy of each

    def __len__(self) -> int:
        return len(self.paths) * (2 if self.fixed_copies else 1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        scan = idx % len(self.paths)
        with Image.open(self.paths[scan]) as img:
            prepared = preprocess_oct_pil(self._vary(img, idx), self.image_hw, mode=self.preprocess_mode)
        if self.transform is not None:
            tensor = self.transform(prepared)
        else:
            tensor = transforms.ToTensor()(prepared)
        return tensor, self.labels[scan]

    def __getitems__(self, indices: list[int]) -> list[tuple[torch.Tensor, int]]:
        """Let PyTorch fetch a batch in threads: every extra loader process reserves gigabytes on Windows."""
        return list(_readers().map(self.__getitem__, indices))

    def _vary(self, img: Image.Image, idx: int) -> Image.Image:
        if self.upload_variation is None or (self.fixed_copies and idx < len(self.paths)):
            return img
        if self.fixed_copies:
            return self.upload_variation(img, torch.Generator().manual_seed(idx))
        return self.upload_variation(img)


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
    row_weights: Sequence[float] | None = None,
) -> WeightedRandomSampler:
    class_weights = compute_class_weights(labels, num_classes, class_names=class_names, boost_map=boost_map).numpy()
    extra = row_weights if row_weights is not None else [1.0] * len(labels)
    sample_weights = [float(class_weights[lbl]) * float(w) for lbl, w in zip(labels, extra, strict=True)]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )
