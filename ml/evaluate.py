"""Comprehensive clinical & calibration evaluation for trained checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

from ml.data.dataset import OCTDataset, build_transforms
from ml.data.preprocessing import parse_hw
from ml.models.factory import RetinaClassifier
from ml.models.safety import compute_ece
from ml.train import prefetch


def collect_logits(
    ckpt: dict[str, Any], rows: pd.DataFrame, device: torch.device, *, tta: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Score every listed scan, prepared the way this checkpoint was trained. Returns the logits and the true labels."""
    image_hw = parse_hw(ckpt["image_size"])
    ds = OCTDataset(
        rows,
        ckpt["classes"],
        build_transforms(image_hw, is_train=False),
        image_size=image_hw,
        preprocess_mode=str(ckpt.get("preprocess_mode", "legacy_stretch")),
    )
    model = RetinaClassifier.from_checkpoint(ckpt).to(device)

    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    with torch.no_grad():
        for images, labels in prefetch(DataLoader(ds, batch_size=32)):
            inp = images.to(device)
            logits = model(inp)
            if tta:
                logits = 0.5 * (logits + model(torch.flip(inp, dims=[3])))
            logits_list.append(logits.float().cpu().numpy())
            labels_list.append(labels.numpy())
    return np.concatenate(logits_list, axis=0), np.concatenate(labels_list, axis=0)


def evaluate_checkpoint(
    checkpoint_path: Path,
    manifest_path: Path,
    split: str = "test",
    *,
    tta: bool = False,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    classes: list[str] = ckpt["classes"]
    temperature = float(ckpt.get("temperature", 1.0))

    df = pd.read_csv(manifest_path)
    eval_df = df[df["split"] == split].reset_index(drop=True)
    if eval_df.empty:
        raise ValueError(f"No rows for split '{split}' in {manifest_path}")

    logits, labels = collect_logits(ckpt, eval_df, device, tta=tta)
    raw_probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    cal_probs = torch.softmax(torch.from_numpy(logits) / temperature, dim=-1).numpy()
    preds = cal_probs.argmax(axis=1)

    cm = confusion_matrix(labels, preds, labels=list(range(len(classes))))
    normal_idx = classes.index("NORMAL") if "NORMAL" in classes else None
    drusen_idx = classes.index("DRUSEN") if "DRUSEN" in classes else None
    false_normal_count = 0
    drusen_to_normal = 0
    total_diseased = 0
    if normal_idx is not None:
        for i in range(len(classes)):
            if i != normal_idx:
                total_diseased += int(cm[i, :].sum())
                false_normal_count += int(cm[i, normal_idx])
        if drusen_idx is not None:
            drusen_to_normal = int(cm[drusen_idx, normal_idx])

    auroc_macro = None
    if len(np.unique(labels)) == len(classes):
        auroc_macro = float(roc_auc_score(labels, cal_probs, multi_class="ovr", average="macro"))

    report = {
        "checkpoint": str(checkpoint_path),
        "split": split,
        "samples": len(labels),
        "classes": classes,
        "input_hw": list(parse_hw(ckpt["image_size"])),
        "preprocess_mode": str(ckpt.get("preprocess_mode", "legacy_stretch")),
        "tta_hflip": tta,
        "temperature": round(temperature, 4),
        "accuracy": round(float((preds == labels).mean()), 5),
        "auroc_macro_ovr": round(auroc_macro, 5) if auroc_macro is not None else None,
        "ece_raw": round(compute_ece(raw_probs, labels), 5),
        "ece_calibrated": round(compute_ece(cal_probs, labels), 5),
        "diseased_cleared_as_normal": false_normal_count,
        "drusen_to_normal": drusen_to_normal,
        "total_diseased": total_diseased,
        "false_normal_rate": round(false_normal_count / max(1, total_diseased), 5),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            labels, preds, target_names=classes, output_dict=True, zero_division=0
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RetinaScope AI checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    result = evaluate_checkpoint(args.checkpoint, args.manifest, args.split, tta=args.tta)
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
