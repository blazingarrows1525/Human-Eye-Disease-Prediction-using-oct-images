"""Unified model factory supporting Tier 0-3 timm backbones, RETFound, and ensembles.

Replaces the legacy 1000-class ImageNet softmax bottleneck with pooled penultimate
features (`num_classes=0`) fed into a regularized classification head.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class RetinaClassifier(nn.Module):
    """Backbone feature extractor + LayerNorm/Dropout/Linear head + embedding hook."""

    def __init__(
        self,
        timm_name: str,
        num_classes: int = 4,
        pretrained: bool = True,
        drop_rate: float = 0.25,
        drop_path_rate: float = 0.2,
        grad_checkpointing: bool = False,
        retfound_checkpoint: str | None = None,
    ) -> None:
        super().__init__()
        self.timm_name = timm_name
        self.num_classes = num_classes

        self.backbone = timm.create_model(
            timm_name,
            pretrained=pretrained,
            num_classes=0,
            drop_path_rate=drop_path_rate,
        )
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        if retfound_checkpoint:
            self._load_retfound_weights(Path(retfound_checkpoint))

        # Infer actual output feature dim in eval mode (handles MobileNetV3's 960->1280 pre_logits head)
        default_input = getattr(self.backbone, "default_cfg", {}).get("input_size", (3, 224, 224))
        probe_h, probe_w = int(default_input[-2]), int(default_input[-1])
        self.backbone.eval()
        with torch.no_grad():
            feat_dim = int(self.backbone(torch.zeros(1, 3, probe_h, probe_w)).shape[-1])
        self.backbone.train()

        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(p=drop_rate),
            nn.Linear(feat_dim, num_classes),
        )

    def _load_retfound_weights(self, ckpt_path: Path) -> None:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"RETFound checkpoint not found: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        self.backbone.load_state_dict(state_dict, strict=False)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.head(features)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.extract_features(x)
        return self.head(features), features

    def forward_with_spatial_fmap(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, spatial_feature_map) for zero-PyTorch ONNX Class Activation Maps."""
        fmap = self.backbone.forward_features(x)
        pooled = self.backbone.forward_head(fmap, pre_logits=True)
        return self.head(pooled), fmap

    def set_backbone_trainable(self, trainable: bool) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = trainable


class RetinaEnsemble(nn.Module):
    """Weighted logit-averaging ensemble combining diverse CNN/ViT/FM families."""

    def __init__(
        self,
        models: Sequence[RetinaClassifier],
        weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if not models:
            raise ValueError("RetinaEnsemble requires at least one member model.")
        self.models = nn.ModuleList(models)
        w = torch.ones(len(models)) if weights is None else torch.tensor(weights, dtype=torch.float32)
        self.register_buffer("weights", w / w.sum())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits_sum: torch.Tensor | None = None
        for model, weight in zip(self.models, self.weights, strict=True):
            out = model(x) * weight
            logits_sum = out if logits_sum is None else logits_sum + out
        assert logits_sum is not None
        return logits_sum


class WeightedFocalLoss(nn.Module):
    """Focal loss with optional class weights and label smoothing for imbalanced OCT classes."""

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()
