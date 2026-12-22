"""Heavier models have to accept the same wide retina crops as the small one, and start from real weights."""

from __future__ import annotations

from pathlib import Path

import pytest
import timm
import torch
import yaml

from ml.data.preprocessing import parse_hw
from ml.models.factory import RetinaClassifier

CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.yaml"))
TINY = "vit_tiny_patch16_224"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_every_training_config_builds_a_model_that_takes_its_images(path: Path) -> None:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    size = parse_hw(config["model"]["image_size"])
    with torch.device("meta"):  # shapes only, so even the largest model costs no memory
        model = RetinaClassifier(config["model"]["timm_name"], len(config["classes"]), pretrained=False, image_hw=size)
        assert model.eval()(torch.zeros(2, 3, *size)).shape == (2, len(config["classes"]))


def test_retfound_weights_stretch_to_wide_scans(tmp_path: Path) -> None:
    square = timm.create_model(TINY, num_classes=0)
    torch.save({"model": square.state_dict()}, tmp_path / "retfound.pth")
    model = RetinaClassifier(
        TINY, pretrained=False, image_hw=(128, 256), retfound_checkpoint=str(tmp_path / "retfound.pth")
    )
    assert torch.equal(model.backbone.blocks[0].attn.qkv.weight, square.blocks[0].attn.qkv.weight)
    assert model(torch.zeros(2, 3, 128, 256)).shape == (2, 4)


def test_training_never_starts_from_missing_or_foreign_retfound_weights(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="retfound_checkpoint"):
        RetinaClassifier(TINY, pretrained=False, retfound_checkpoint="")
    torch.save({"model": {"something.else": torch.zeros(1)}}, tmp_path / "foreign.pth")
    with pytest.raises(ValueError, match="do not fit"):
        RetinaClassifier(TINY, pretrained=False, retfound_checkpoint=str(tmp_path / "foreign.pth"))


def test_a_saved_checkpoint_rebuilds_the_same_model(tmp_path: Path) -> None:
    model = RetinaClassifier(TINY, pretrained=False, image_hw=(64, 128)).eval()
    checkpoint = {
        "classes": ["CNV", "DME", "DRUSEN", "NORMAL"],
        "config": {"model": {"timm_name": TINY, "image_size": [64, 128]}},
        "state_dict": model.state_dict(),
    }
    scan = torch.rand(1, 3, 64, 128)
    assert torch.equal(RetinaClassifier.from_checkpoint(checkpoint)(scan), model(scan))
