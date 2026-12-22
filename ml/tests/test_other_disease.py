"""Scans of diseases outside the four classes teach the model one thing: this is not normal, and I am unsure which."""

from __future__ import annotations

import threading
import time

import pytest
import torch

from ml.data.dataset import build_weighted_sampler
from ml.models.factory import WeightedFocalLoss
from ml.train import prefetch

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]
OTHER = len(CLASSES)


def loss_of(probabilities: list[float], target: int) -> float:
    criterion = WeightedFocalLoss(label_smoothing=0.0, normal_index=CLASSES.index("NORMAL"))
    return criterion(torch.tensor([probabilities]).log(), torch.tensor([target])).item()


def test_other_disease_loss_punishes_normal_most_and_a_confident_guess_next() -> None:
    unsure = loss_of([0.333, 0.333, 0.333, 0.001], OTHER)
    confident_guess = loss_of([0.97, 0.01, 0.01, 0.01], OTHER)
    called_normal = loss_of([0.01, 0.01, 0.01, 0.97], OTHER)
    assert unsure == pytest.approx(0.0, abs=0.01)
    assert unsure < confident_guess < called_normal


def test_known_classes_keep_their_loss_when_other_scans_share_the_batch() -> None:
    criterion = WeightedFocalLoss(normal_index=3)
    logits = torch.randn(3, 4, generator=torch.Generator().manual_seed(0))
    mixed = criterion(logits, torch.tensor([0, OTHER, 3]))
    apart = (2 * criterion(logits[[0, 2]], torch.tensor([0, 3])) + criterion(logits[[1]], torch.tensor([OTHER]))) / 3
    assert mixed.item() == pytest.approx(apart.item(), rel=1e-5)


def test_row_weights_draw_scarce_scanners_more_often() -> None:
    sampler = build_weighted_sampler([0, 0, 1, 1], 2, row_weights=[1.0, 3.0, 1.0, 1.0])
    weights = sampler.weights.tolist()
    assert weights[1] == pytest.approx(3 * weights[0])
    assert weights[2] == pytest.approx(weights[3])


def test_prefetch_keeps_order_and_loads_ahead_on_another_thread() -> None:
    seen: list[int] = []

    def batches():
        for i in range(6):
            seen.append(threading.get_ident())
            yield i

    stream = prefetch(batches(), depth=2)
    assert next(stream) == 0
    time.sleep(0.2)
    assert 2 <= len(seen) <= 4, "loads a little ahead, but not everything"
    assert list(stream) == [1, 2, 3, 4, 5]
    assert threading.get_ident() not in seen


def test_prefetch_passes_on_a_loading_error() -> None:
    def broken():
        yield 1
        raise ValueError("unreadable scan")

    stream = prefetch(broken())
    assert next(stream) == 1
    with pytest.raises(ValueError, match="unreadable scan"):
        next(stream)
