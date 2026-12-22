"""Real uploads are zoomed, squashed, framed, inverted and re-compressed. Training must show the model that,
without ever turning the retina upside down or cropping it out of the picture."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from ml.data.dataset import OCTDataset, RandomUploadVariation, build_transforms

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]
SEEDS = range(160)


def synthetic_scan(width: int = 768, height: int = 496) -> Image.Image:
    """Dark vitreous, a dim inner retina, then a bright RPE line below it: a scan with an unmistakable 'up'."""
    scan = np.full((height, width), 12, dtype=np.uint8)
    scan[200:270] = 90
    scan[270:286] = 235
    scan[286:360] = 60
    return Image.fromarray(scan).convert("RGB")


def vary(seed: int, image: Image.Image | None = None) -> np.ndarray:
    torch.manual_seed(seed)
    return np.asarray(RandomUploadVariation()(image or synthetic_scan()).convert("L"), dtype=np.float32)


def looks_inverted(gray: np.ndarray) -> bool:
    """The top strip inside any window frame is vitreous: dark in a normal scan, bright in an inverted one."""
    h, w = gray.shape
    return float(np.median(gray[int(0.22 * h) : int(0.30 * h), int(0.3 * w) : int(0.7 * w)])) > 128


@pytest.fixture(scope="module")
def outputs() -> list[np.ndarray]:
    return [vary(seed) for seed in SEEDS]


def test_shapes_cover_squashed_and_stretched_uploads(outputs: list[np.ndarray]) -> None:
    ratios = [g.shape[1] / g.shape[0] for g in outputs]
    source = 768 / 496
    assert min(ratios) < source / 1.3
    assert max(ratios) > source * 1.5


def test_some_uploads_are_inverted_but_most_are_not(outputs: list[np.ndarray]) -> None:
    share = np.mean([looks_inverted(g) for g in outputs])
    assert 0.02 < share < 0.30


def test_some_uploads_sit_inside_a_flat_window_frame(outputs: list[np.ndarray]) -> None:
    framed = [g for g in outputs if g[:4].std() < 6 and g[-4:].std() < 6 and g[:, :4].std() < 6]
    assert 0.05 < len(framed) / len(outputs) < 0.6


def test_retina_is_never_cropped_out_or_turned_upside_down(outputs: list[np.ndarray]) -> None:
    for seed, gray in zip(SEEDS, outputs, strict=True):
        if looks_inverted(gray):
            gray = 255.0 - gray
        column = gray[:, int(0.45 * gray.shape[1]) : int(0.55 * gray.shape[1])].mean(axis=1)
        inside = slice(int(0.18 * len(column)), int(0.86 * len(column)))  # clear of any window frame
        rpe = int(np.argmax(column[inside])) + inside.start
        reach = max(3, len(column) // 14)
        inner_retina = np.median(column[max(0, rpe - 2 * reach) : rpe - reach // 2])
        choroid = np.median(column[rpe + reach : rpe + 2 * reach])
        assert column[rpe] > 1.25 * column.mean(), f"seed {seed}: the bright RPE line is gone"
        assert inner_retina > choroid, f"seed {seed}: upside down"


def test_variation_follows_the_torch_seed_so_loader_workers_do_not_repeat_each_other() -> None:
    assert np.array_equal(vary(7), vary(7))
    assert any(vary(7).shape != vary(s).shape for s in range(8, 14))


def test_zero_probability_leaves_the_upload_untouched() -> None:
    scan = synthetic_scan()
    assert np.array_equal(np.asarray(RandomUploadVariation(p=0.0)(scan)), np.asarray(scan))


@pytest.fixture
def one_scan_frame(tmp_path: Path) -> pd.DataFrame:
    path = tmp_path / "scan.png"
    synthetic_scan(width=900).save(path)
    return pd.DataFrame({"path": [str(path)], "label": ["DRUSEN"]})


def test_dataset_varies_the_upload_before_the_shared_crop(one_scan_frame: pd.DataFrame) -> None:
    seen: list[tuple[int, int]] = []

    def record(image: Image.Image) -> Image.Image:
        seen.append(image.size)
        return image

    dataset = OCTDataset(
        one_scan_frame,
        CLASSES,
        build_transforms((256, 512), is_train=False),
        image_size=(256, 512),
        upload_variation=record,
    )
    tensor, label = dataset[0]
    assert seen == [(900, 496)]
    assert tuple(tensor.shape) == (3, 256, 512)
    assert label == CLASSES.index("DRUSEN")


def validation_set(frame: pd.DataFrame) -> OCTDataset:
    return OCTDataset(
        frame,
        CLASSES,
        build_transforms((256, 512), is_train=False),
        image_size=(256, 512),
        upload_variation=RandomUploadVariation(p=1.0),
        fixed_copies=True,
    )


def test_validation_adds_one_varied_copy_that_is_identical_every_epoch(one_scan_frame: pd.DataFrame) -> None:
    plain = OCTDataset(one_scan_frame, CLASSES, build_transforms((256, 512), is_train=False), image_size=(256, 512))
    dataset = validation_set(one_scan_frame)
    assert len(dataset) == 2
    assert torch.equal(dataset[0][0], plain[0][0]), "the first half stays clean"
    torch.manual_seed(1)
    first = dataset[1][0]
    torch.manual_seed(999)
    assert torch.equal(first, dataset[1][0])
    assert not torch.equal(first, plain[0][0])


def test_a_batch_read_in_threads_matches_reading_scans_one_by_one(one_scan_frame: pd.DataFrame) -> None:
    dataset = validation_set(one_scan_frame)
    order = [1, 0, 1, 1, 0, 1]
    batch = dataset.__getitems__(order)
    assert len(batch) == len(order)
    for (tensor, label), index in zip(batch, order, strict=True):
        assert torch.equal(tensor, dataset[index][0])
        assert label == dataset[index][1]


def test_reading_many_batches_does_not_pile_up_threads(one_scan_frame: pd.DataFrame) -> None:
    process = pytest.importorskip("psutil").Process()
    dataset = validation_set(one_scan_frame)
    dataset.__getitems__([0] * 8)
    settled = process.num_threads()
    for _ in range(3):
        dataset.__getitems__([0] * 8)
    assert process.num_threads() <= settled + 4
