"""The classifiers: any timm backbone, or RETFound's weights, with a small head on top. Also ensembles and the loss."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import checkpoint_filter_fn

from ml.data.preprocessing import parse_hw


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
        image_hw: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        if retfound_checkpoint == "":
            raise ValueError("Set retfound_checkpoint to the weights file. Without it, training starts from noise.")
        self.timm_name = timm_name
        self.num_classes = num_classes

        # Transformers are built for one image size and stretch their pretrained position embeddings to fit it.
        defaults = timm.get_pretrained_cfg(timm_name)
        fixed = image_hw is not None and defaults is not None and defaults.fixed_input_size
        self.backbone = timm.create_model(
            timm_name,
            pretrained=pretrained,
            num_classes=0,
            drop_path_rate=drop_path_rate,
            **({"img_size": image_hw} if fixed else {}),
        )
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        if retfound_checkpoint:
            self._load_retfound_weights(Path(retfound_checkpoint))

        # Infer actual output feature dim in eval mode (handles MobileNetV3's 960->1280 pre_logits head)
        default_input = getattr(self.backbone, "default_cfg", {}).get("input_size", (3, 224, 224))
        probe_h, probe_w = image_hw if fixed else (int(default_input[-2]), int(default_input[-1]))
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
        missing, _ = self.backbone.load_state_dict(checkpoint_filter_fn(checkpoint, self.backbone), strict=False)
        if missing:  # extra keys are fine: the file also holds the decoder RETFound was pretrained with
            raise ValueError(f"The weights in {ckpt_path.name} do not fit {self.timm_name}: no {missing[0]}")

    @classmethod
    def from_checkpoint(cls, checkpoint: dict[str, Any]) -> RetinaClassifier:
        """Rebuild a trained model the way it was saved, ready to read scans."""
        config = checkpoint["config"]["model"]
        size = config.get("image_size")
        model = cls(
            str(config["timm_name"]),
            len(checkpoint["classes"]),
            pretrained=False,
            image_hw=parse_hw(size) if size else None,
        )
        model.load_state_dict(checkpoint["state_dict"])
        return model.eval()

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
    """Focal loss with optional class weights and label smoothing for imbalanced OCT classes.

    With ``normal_index`` set, a target just past the last class marks a disease the model has no class for. Its loss
    is lowest when the disease classes share the probability evenly and NORMAL gets none: "not normal, unsure which".
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.05,
        normal_index: int | None = None,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.normal_index = normal_index
        self.label_smoothing = label_smoothing
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.normal_index is None:
            return self._focal(logits, targets).mean()
        known = targets < logits.shape[-1]
        log_p = F.log_softmax(logits[~known].float(), dim=-1)
        log_sick = torch.cat([log_p[:, : self.normal_index], log_p[:, self.normal_index + 1 :]], dim=-1)
        other = -log_sick.mean(dim=-1) - math.log(logits.shape[-1] - 1)
        return torch.cat([self._focal(logits[known], targets[known]), other]).mean()

    def _focal(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma) * ce
