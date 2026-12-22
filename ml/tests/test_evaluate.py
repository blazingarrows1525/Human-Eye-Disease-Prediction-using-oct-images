"""Both scoring scripts have to prepare scans the way the model was trained on them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ml.evaluate import evaluate_checkpoint
from ml.evaluate_ensemble import evaluate_ensemble
from ml.models.factory import RetinaClassifier

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]


def test_an_ensemble_of_one_model_answers_like_the_model_alone(tmp_path: Path) -> None:
    torch.manual_seed(0)
    checkpoint = tmp_path / "wide.pt"
    saved = {
        "classes": CLASSES,
        "config": {"model": {"timm_name": "resnet18", "image_size": [64, 96]}},
        "image_size": [64, 96],
        "input_height": 64,
        "input_width": 96,
        "preprocess_mode": "retinal_roi_letterbox",
        "state_dict": RetinaClassifier("resnet18", pretrained=False).state_dict(),
    }
    torch.save(saved, checkpoint)
    rng = np.random.default_rng(0)
    rows = []
    for split in ("val", "test"):
        for level, label in enumerate(CLASSES):
            for copy in range(3):
                path = tmp_path / f"{split}-{label}-{copy}.png"
                Image.fromarray((rng.random((64, 96)) * 40 + 50 * level).astype(np.uint8)).save(path)
                rows.append({"path": str(path), "label": label, "split": split})
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    alone = evaluate_checkpoint(checkpoint, manifest)
    together = evaluate_ensemble([checkpoint, checkpoint], manifest)

    assert together["samples"] == alone["samples"] == 12
    assert together["confusion_matrix"] == alone["confusion_matrix"]
