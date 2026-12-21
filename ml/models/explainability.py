"""Pure PyTorch Grad-CAM++ saliency engine for retinal OCT interpretability."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def find_last_spatial_conv_layer(
    model: nn.Module,
    sample_input: torch.Tensor,
) -> nn.Module:
    """Select the deepest Conv2d producing spatial resolution >= 2x2 (avoids 1x1 heads)."""
    candidates: list[nn.Module] = []
    hooks = []

    def make_hook(mod: nn.Module):
        def hook(_m: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            if isinstance(out, torch.Tensor) and out.ndim == 4:
                if out.shape[-2] >= 2 and out.shape[-1] >= 2:
                    candidates.append(mod)

        return hook

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(make_hook(module)))

    try:
        with torch.no_grad():
            model(sample_input)
    finally:
        for h in hooks:
            h.remove()

    if not candidates:
        raise ValueError("No spatial Conv2d layer (>= 2x2) found for Grad-CAM++.")
    return candidates[-1]


def generate_gradcam_heatmap(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    target_layer: nn.Module | None = None,
) -> tuple[np.ndarray, int]:
    """Generate a normalized [0, 1] Grad-CAM++ heatmap for a single (1, C, H, W) tensor."""
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError(f"Expected (1, C, H, W) tensor, got {tuple(input_tensor.shape)}")

    was_training = model.training
    model.eval()
    layer = target_layer or find_last_spatial_conv_layer(model, input_tensor.detach())
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_m: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        # Hook the tensor directly (avoids BackwardHookFunction clashes with inplace activations)
        activations.append(out.detach())
        if out.requires_grad:
            out.register_hook(lambda grad: gradients.append(grad.detach()))

    h_fwd = layer.register_forward_hook(fwd_hook)
    try:
        with torch.enable_grad():
            x = input_tensor.clone().detach().requires_grad_(True)
            logits = model(x)
            cls_idx = int(logits.argmax(dim=-1).item()) if target_class is None else target_class
            score = logits[0, cls_idx]
            model.zero_grad(set_to_none=True)
            score.backward()

        act = activations[0][0]
        grad = gradients[0][0]

        grad_sq = grad**2
        grad_cu = grad_sq * grad
        denom = 2.0 * grad_sq + (act * grad_cu).sum(dim=(1, 2), keepdim=True) + 1e-7
        alpha = grad_sq / denom
        weights = (alpha * F.relu(grad)).sum(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0, keepdim=True)).unsqueeze(0)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-7)
        return cam_np.astype(np.float32), cls_idx
    finally:
        h_fwd.remove()
        model.train(was_training)


def render_overlay_image(
    base_rgb: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:
    """Blend a [0, 1] heatmap onto an RGB OCT scan using a clinical cyan-amber-coral LUT."""
    w, h = base_rgb.size
    hm_img = Image.fromarray((np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8)).resize(
        (w, h), Image.Resampling.BILINEAR
    )
    t = np.asarray(hm_img, dtype=np.float32) / 255.0

    r = np.clip(1.6 * t - 0.15, 0.0, 1.0)
    g = np.clip(np.where(t < 0.5, 1.4 * t + 0.15, 1.6 * (1.0 - t) + 0.15), 0.0, 1.0)
    b = np.clip(1.0 - 1.5 * t, 0.0, 1.0)
    lut = np.stack([r, g, b], axis=-1) * 255.0

    base_arr = np.asarray(base_rgb.convert("RGB"), dtype=np.float32)
    mask = t[..., None] * alpha
    blended = np.clip(base_arr * (1.0 - mask) + lut * mask, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended)
