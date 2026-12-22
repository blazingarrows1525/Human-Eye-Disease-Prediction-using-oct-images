"""A resumed run is judged on today's validation set, not on the score stored in the checkpoint it starts from."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ml.models.factory import RetinaClassifier
from ml.train import train

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]
TIMM_NAME = "resnet18"


def write_manifest(folder: Path) -> Path:
    rng = np.random.default_rng(0)
    rows = []
    for split in ("train", "val"):
        for level, label in enumerate(CLASSES):
            for copy in range(4):
                path = folder / f"{split}-{label}-{copy}.png"
                Image.fromarray((rng.random((64, 96)) * 40 + 50 * level).astype(np.uint8)).save(path)
                rows.append({"path": str(path), "label": label, "split": split})
    manifest = folder / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


def test_resume_ignores_the_stored_score_and_validates_on_varied_uploads(tmp_path: Path) -> None:
    start = tmp_path / "start.pt"
    torch.manual_seed(0)
    model = RetinaClassifier(timm_name=TIMM_NAME, num_classes=4, pretrained=False)
    torch.save({"state_dict": model.state_dict(), "best_val_macro_f1": 0.999}, start)
    cfg = {
        "experiment_name": "resume",
        "classes": CLASSES,
        "model": {"timm_name": TIMM_NAME, "image_size": [64, 96], "pretrained": False},
        "training": {"epochs": 1, "batch_size": 8, "num_workers": 0, "lr": 1e-3, "upload_variation": True},
        "output_dir": str(tmp_path / "out"),
    }

    summary = train(cfg, write_manifest(tmp_path), resume_from=start)

    assert summary["resumed_val_macro_f1"] < 0.9
    assert summary["val_images"] == 32, "16 clean scans plus one varied copy of each"
