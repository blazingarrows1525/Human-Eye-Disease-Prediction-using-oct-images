"""Evaluate a weighted logit-averaging ensemble across multiple trained checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from ml.evaluate import collect_logits
from ml.models.safety import TemperatureScaler, compute_ece


def evaluate_ensemble(
    checkpoints: list[Path],
    manifest_path: Path,
    weights: list[float] | None = None,
    val_split: str = "val",
    test_split: str = "test",
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(manifest_path)
    val_df = df[df["split"] == val_split].reset_index(drop=True)
    test_df = df[df["split"] == test_split].reset_index(drop=True)

    w = np.ones(len(checkpoints), dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
    w = w / w.sum()

    val_sum: np.ndarray | None = None
    test_sum: np.ndarray | None = None
    val_labels: np.ndarray | None = None
    test_labels: np.ndarray | None = None
    classes: list[str] = []

    for ckpt_path, weight in zip(checkpoints, w, strict=True):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        v_logits, v_labels = collect_logits(ckpt, val_df, device)
        t_logits, t_labels = collect_logits(ckpt, test_df, device)
        classes = [c.upper() for c in ckpt["classes"]]
        val_labels = v_labels
        test_labels = t_labels
        val_sum = v_logits * weight if val_sum is None else val_sum + v_logits * weight
        test_sum = t_logits * weight if test_sum is None else test_sum + t_logits * weight

    assert val_sum is not None and test_sum is not None
    assert val_labels is not None and test_labels is not None

    scaler = TemperatureScaler()
    temp = scaler.fit(torch.from_numpy(val_sum), torch.from_numpy(val_labels).long())
    raw_probs = torch.softmax(torch.from_numpy(test_sum), dim=-1).numpy()
    cal_probs = torch.softmax(torch.from_numpy(test_sum) / temp, dim=-1).numpy()
    preds = cal_probs.argmax(axis=1)

    cm = confusion_matrix(test_labels, preds, labels=list(range(len(classes))))
    normal_idx = classes.index("NORMAL") if "NORMAL" in classes else None
    false_normal = 0
    total_diseased = 0
    if normal_idx is not None:
        for i in range(len(classes)):
            if i != normal_idx:
                total_diseased += int(cm[i, :].sum())
                false_normal += int(cm[i, normal_idx])

    auroc = float(roc_auc_score(test_labels, cal_probs, multi_class="ovr", average="macro"))
    return {
        "ensemble_members": [str(p.parent.name) for p in checkpoints],
        "weights": [round(float(x), 4) for x in w],
        "split": test_split,
        "samples": len(test_labels),
        "classes": classes,
        "temperature": round(temp, 4),
        "accuracy": round(float((preds == test_labels).mean()), 5),
        "auroc_macro_ovr": round(auroc, 5),
        "ece_raw": round(compute_ece(raw_probs, test_labels), 5),
        "ece_calibrated": round(compute_ece(cal_probs, test_labels), 5),
        "diseased_cleared_as_normal": false_normal,
        "total_diseased": total_diseased,
        "false_normal_rate": round(false_normal / max(1, total_diseased), 5),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            test_labels, preds, target_names=classes, output_dict=True, zero_division=0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate weighted logit-averaging ensemble.")
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--weights", nargs="*", type=float, default=None)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("artifacts/ensemble_kermany1k/eval_test.json"))
    args = parser.parse_args()

    res = evaluate_ensemble(args.checkpoints, args.manifest, args.weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
