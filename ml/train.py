"""Reproducible PyTorch training CLI for RetinaScope AI.

Supports AMP fp16/bf16, gradient accumulation, gradient checkpointing, EMA weights,
weighted focal loss / label smoothing, cosine warmup schedule, early stopping on
validation macro-F1, and JSON metric logs (no pickle!).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from ml.data import OTHER_DISEASE
from ml.data.dataset import (
    OCTDataset,
    RandomUploadVariation,
    build_transforms,
    build_weighted_sampler,
    compute_class_weights,
)
from ml.data.preprocessing import parse_hw
from ml.models.factory import RetinaClassifier, WeightedFocalLoss
from ml.models.safety import TemperatureScaler, compute_ece, fit_ood_detector, optimize_urgent_thresholds


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters(), strict=True):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def build_lr_lambda(total_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return lr_lambda


def prefetch(batches: Iterable[Any], depth: int = 3) -> Iterator[Any]:
    """Load batches on a background thread: the GPU need not wait, and no loader process has to reserve memory."""
    source = iter(batches)
    end = object()
    with ThreadPoolExecutor(1) as loader:
        waiting = deque(loader.submit(next, source, end) for _ in range(depth))
        while (batch := waiting.popleft().result()) is not end:
            waiting.append(loader.submit(next, source, end))
            yield batch


def run_eval(
    model: RetinaClassifier,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    use_amp: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_embs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for images, labels in prefetch(loader):
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
                logits, embs = model.forward_with_features(images)
            all_logits.append(logits.float().cpu().numpy())
            all_embs.append(embs.float().cpu().numpy())
            all_labels.append(labels.numpy())
    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_embs, axis=0),
        np.concatenate(all_labels, axis=0),
    )


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def train(
    cfg: dict[str, Any],
    manifest_path: Path,
    max_epochs_override: int | None = None,
    resume_from: Path | None = None,
) -> dict[str, Any]:
    seed_everything(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes: list[str] = [c.upper() for c in cfg["classes"]]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        raise ValueError("Manifest must contain non-empty 'train' and 'val' splits.")

    image_hw = parse_hw(model_cfg["image_size"])
    preprocess_mode = str(model_cfg.get("preprocess_mode", "retinal_roi_letterbox"))
    strong_aug = bool(train_cfg.get("strong_aug", True))
    vary_uploads = bool(train_cfg.get("upload_variation", False))
    class_boost_raw = train_cfg.get("class_boost", {})
    class_boost = (
        {str(k).upper(): float(v) for k, v in class_boost_raw.items()}
        if isinstance(class_boost_raw, dict)
        else {}
    )

    train_ds = OCTDataset(
        train_df,
        classes,
        build_transforms(image_hw, is_train=True, strong_aug=strong_aug),
        image_size=image_hw,
        preprocess_mode=preprocess_mode,
        upload_variation=RandomUploadVariation() if vary_uploads else None,
    )
    val_ds = OCTDataset(
        val_df,
        classes,
        build_transforms(image_hw, is_train=False),
        image_size=image_hw,
        preprocess_mode=preprocess_mode,
        # Checkpoint choice, temperature and OOD limits must reflect awkward uploads too, not only clean exports.
        upload_variation=RandomUploadVariation(p=1.0) if vary_uploads else None,
        fixed_copies=vary_uploads,
    )

    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg.get("num_workers", 2))
    sampler = (
        build_weighted_sampler(
            train_ds.labels,
            len(classes) + 1,
            class_names=[*classes, OTHER_DISEASE],
            boost_map=class_boost,
            row_weights=train_df["weight"].tolist() if "weight" in train_df else None,
        )
        if train_cfg.get("use_class_weights", True)
        else None
    )
    use_pin_memory = bool(train_cfg.get("pin_memory", device.type == "cuda" and os.name != "nt"))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    model = RetinaClassifier(
        timm_name=str(model_cfg["timm_name"]),
        num_classes=len(classes),
        pretrained=bool(model_cfg.get("pretrained", True)) and resume_from is None,
        drop_rate=float(model_cfg.get("drop_rate", 0.25)),
        drop_path_rate=float(model_cfg.get("drop_path_rate", 0.2)),
        grad_checkpointing=bool(model_cfg.get("grad_checkpointing", False)),
        retfound_checkpoint=model_cfg.get("retfound_checkpoint") if resume_from is None else None,
        image_hw=image_hw,
    ).to(device)
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    resumed_f1: float | None = None
    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        # The stored score may come from another validation set, so measure the starting point on this one.
        start_logits, _, start_labels = run_eval(model, val_loader, device, use_amp)
        resumed_f1 = float(f1_score(start_labels, start_logits.argmax(axis=1), average="macro", zero_division=0))
        print(f"Resumed weights from {resume_from} (val_macro_f1 here={resumed_f1:.5f})", flush=True)
    ema_model = copy.deepcopy(model).to(device)
    ema_decay = float(train_cfg.get("ema_decay", 0.999))

    # Use gentle explicit class weights (without double-counting if weighted sampler is already active).
    if train_cfg.get("use_class_weights", True) and sampler is None:
        class_weights: torch.Tensor | None = compute_class_weights(
            [i for i in train_ds.labels if i < len(classes)], len(classes), class_names=classes, boost_map=class_boost
        ).to(device)
    elif class_boost:
        boost_vec = [float(class_boost.get(c, 1.0)) for c in classes]
        class_weights = torch.tensor(boost_vec, dtype=torch.float32, device=device)
    else:
        class_weights = None
    loss_type = str(train_cfg.get("loss", "focal")).lower()
    if loss_type == "focal":
        criterion: nn.Module = WeightedFocalLoss(
            gamma=float(train_cfg.get("focal_gamma", 2.0)),
            weight=class_weights,
            label_smoothing=float(train_cfg.get("label_smoothing", 0.05)),
            normal_index=classes.index("NORMAL"),
        )
    else:
        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=float(train_cfg.get("label_smoothing", 0.05)),
        )

    epochs = int(max_epochs_override or train_cfg["epochs"])
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    freeze_epochs = int(model_cfg.get("freeze_backbone_epochs", 0))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 1e-2)),
    )
    total_steps = max(1, (len(train_loader) * epochs) // max(1, grad_accum))
    warmup_steps = max(1, (len(train_loader) * int(train_cfg.get("warmup_epochs", 1))) // max(1, grad_accum))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, build_lr_lambda(total_steps, warmup_steps))
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = resumed_f1 if resumed_f1 is not None else -1.0
    best_epoch = 0
    patience = int(train_cfg.get("early_stop_patience", 5))
    bad_epochs = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.set_backbone_trainable(resume_from is not None or epoch > freeze_epochs)
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, (images, labels) in enumerate(prefetch(train_loader), start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels) / grad_accum
            scaler.scale(loss).backward()
            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                update_ema(ema_model, model, ema_decay)
            running_loss += float(loss.item()) * grad_accum

        val_logits, val_embs, val_labels = run_eval(ema_model, val_loader, device, use_amp)
        val_probs = torch.softmax(torch.from_numpy(val_logits), dim=-1).numpy()
        val_preds = val_probs.argmax(axis=1)
        macro_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
        val_acc = float((val_preds == val_labels).mean())
        duration_s = round(time.perf_counter() - t0, 2)

        record = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, len(train_loader)), 5),
            "val_accuracy": round(val_acc, 5),
            "val_macro_f1": round(macro_f1, 5),
            "lr": round(optimizer.param_groups[0]["lr"], 8),
            "duration_s": duration_s,
        }
        history.append(record)
        print(json.dumps(record), flush=True)

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_epoch = epoch
            bad_epochs = 0
            temp_scaler = TemperatureScaler()
            temp = temp_scaler.fit(torch.from_numpy(val_logits), torch.from_numpy(val_labels).long())
            cal_probs = torch.softmax(torch.from_numpy(val_logits) / temp, dim=-1).numpy()
            ood = fit_ood_detector(val_logits, cal_probs, val_embs, temperature=temp)
            thresholds = optimize_urgent_thresholds(cal_probs, val_labels, classes)

            torch.save(
                {
                    "state_dict": ema_model.state_dict(),
                    "config": cfg,
                    "classes": classes,
                    "image_size": image_hw[0] if image_hw[0] == image_hw[1] else list(image_hw),
                    "input_height": image_hw[0],
                    "input_width": image_hw[1],
                    "preprocess_mode": preprocess_mode,
                    "temperature": temp,
                    "thresholds": thresholds,
                    "ece_after_scaling": compute_ece(cal_probs, val_labels),
                    "ood_state": {
                        "energy_threshold": ood.energy_threshold,
                        "entropy_threshold": ood.entropy_threshold,
                        "mahalanobis_threshold": ood.mahalanobis_threshold,
                        "mean_embedding": ood.mean_embedding.tolist() if ood.mean_embedding is not None else None,
                        "inv_cov_diag": ood.inv_cov_diag.tolist() if ood.inv_cov_diag is not None else None,
                    },
                    "best_val_macro_f1": best_f1,
                    "best_epoch": best_epoch,
                },
                out_dir / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch} (best={best_f1:.4f} at epoch {best_epoch})")
                break

    best_path = out_dir / "best.pt"
    summary = {
        "experiment_name": cfg["experiment_name"],
        "timm_name": model_cfg["timm_name"],
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 5),
        "resumed_val_macro_f1": round(resumed_f1, 5) if resumed_f1 is not None else None,
        "val_images": len(val_ds),
        "checkpoint_path": str(best_path),
        "checkpoint_sha256": sha256_path(best_path) if best_path.exists() else None,
        "history": history,
    }
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RetinaScope AI model.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train(cfg, args.manifest, max_epochs_override=args.epochs, resume_from=args.resume)


if __name__ == "__main__":
    main()
