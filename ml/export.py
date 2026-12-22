"""Export trained RetinaScope AI checkpoint to ONNX with parity verification."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ml.data.dataset import IMAGENET_MEAN, IMAGENET_STD
from ml.data.preprocessing import parse_hw
from ml.models.factory import RetinaClassifier


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class _CamExportWrapper(torch.nn.Module):
    def __init__(self, model: RetinaClassifier) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.forward_with_spatial_fmap(x)


def export_onnx(
    checkpoint_path: Path,
    output_dir: Path,
    opset: int = 18,
    atol: float = 1e-3,
    tta_hflip: bool = False,
    include_cam: bool = False,
) -> dict[str, object]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    classes: list[str] = ckpt["classes"]
    if "input_height" in ckpt and "input_width" in ckpt:
        input_h, input_w = int(ckpt["input_height"]), int(ckpt["input_width"])
    else:
        input_h, input_w = parse_hw(ckpt["image_size"])
    preprocess_mode = str(ckpt.get("preprocess_mode", "legacy_stretch"))
    timm_name = str(cfg["model"]["timm_name"])

    model = RetinaClassifier(
        timm_name=timm_name,
        num_classes=len(classes),
        pretrained=False,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "model.onnx"
    dummy = torch.randn(1, 3, input_h, input_w, dtype=torch.float32)

    cam_head: dict[str, object] | None = None
    if include_cam:
        wrapper = _CamExportWrapper(model).eval()
        torch.onnx.export(
            wrapper,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits", "fmap"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "fmap": {0: "batch"}},
            opset_version=opset,
            dynamo=False,
        )
        # Store exact classifier head weights for zero-PyTorch CAM projection in NumPy.
        head_ln = model.head[0]
        head_fc = model.head[2]
        assert isinstance(head_ln, torch.nn.LayerNorm) and isinstance(head_fc, torch.nn.Linear)
        cam_head = {
            "ln_weight": [round(float(v), 6) for v in head_ln.weight.detach().cpu().tolist()],
            "ln_bias": [round(float(v), 6) for v in head_ln.bias.detach().cpu().tolist()],
            "ln_eps": float(head_ln.eps),
            "cls_weight": [[round(float(v), 6) for v in row] for row in head_fc.weight.detach().cpu().tolist()],
            "cls_bias": [round(float(v), 6) for v in head_fc.bias.detach().cpu().tolist()],
        }
    else:
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=opset,
            dynamo=False,
        )

    with torch.no_grad():
        pt_out = model(dummy).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["logits"], {"input": dummy.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_abs_diff > atol:
        raise RuntimeError(f"ONNX parity check failed: max_abs_diff={max_abs_diff:.6f} > {atol}")

    manifest: dict[str, object] = {
        "model_id": cfg.get("experiment_name", timm_name),
        "timm_name": timm_name,
        "classes": classes,
        "image_size": input_h,
        "input_height": input_h,
        "input_width": input_w,
        "preprocess_mode": preprocess_mode,
        "tta_hflip": bool(tta_hflip),
        "cam_enabled": bool(include_cam),
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "temperature": float(ckpt.get("temperature", 1.0)),
        "thresholds": ckpt.get("thresholds", {}),
        "ood_state": ckpt.get("ood_state", {}),
        "onnx_file": onnx_path.name,
        "onnx_sha256": sha256_file(onnx_path),
        "parity_max_abs_diff": round(max_abs_diff, 7),
        "best_val_macro_f1": float(ckpt.get("best_val_macro_f1", 0.0)),
    }
    if cam_head is not None:
        manifest["cam_head"] = cam_head
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export checkpoint to verified ONNX bundle.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--tta-hflip", action="store_true")
    parser.add_argument("--include-cam", action="store_true")
    args = parser.parse_args()

    manifest = export_onnx(
        args.checkpoint,
        args.out_dir,
        opset=args.opset,
        tta_hflip=args.tta_hflip,
        include_cam=args.include_cam,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
