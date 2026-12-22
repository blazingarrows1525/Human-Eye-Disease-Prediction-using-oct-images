"""Model registry runtime supporting ONNX (SHA-256 verified) and PyTorch checkpoints."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
import urllib.request
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from app.services.preprocessing import parse_hw, preprocess_oct_pil_with_meta
from PIL import Image


def _render_cam_overlay_data_url(
    original: Image.Image,
    fmap: np.ndarray,
    cam_head: dict[str, Any],
    class_idx: int,
    roi_box: tuple[int, int, int, int],
    content_box: tuple[int, int, int, int],
    canvas_hw: tuple[int, int],
) -> str:
    """Compute exact ConvNeXt Class Activation Map in pure NumPy (zero PyTorch!) and align to original."""
    # fmap: [C, H, W]
    c_dim, h_dim, w_dim = fmap.shape
    spatial = fmap.reshape(c_dim, -1).T.astype(np.float32)  # [H*W, C]
    ln_w = np.asarray(cam_head["ln_weight"], dtype=np.float32)
    ln_b = np.asarray(cam_head["ln_bias"], dtype=np.float32)
    ln_eps = float(cam_head.get("ln_eps", 1e-5))
    cls_w = np.asarray(cam_head["cls_weight"][class_idx], dtype=np.float32)

    mu = spatial.mean(axis=1, keepdims=True)
    var = spatial.var(axis=1, keepdims=True)
    normed = (spatial - mu) / np.sqrt(var + ln_eps)
    normed = normed * ln_w + ln_b
    cam = (normed @ cls_w).reshape(h_dim, w_dim)
    cam = np.maximum(cam, 0.0)
    mx = float(cam.max())
    cam = cam / mx if mx > 1e-8 else np.zeros_like(cam)

    # Upsample CAM to full (canvas_H, canvas_W), slice content_box, resize onto roi_box of original.
    canvas_h, canvas_w = canvas_hw
    cam_canvas = np.asarray(
        Image.fromarray((cam * 255.0).astype(np.uint8), mode="L").resize(
            (canvas_w, canvas_h), Image.Resampling.BICUBIC
        ),
        dtype=np.float32,
    ) / 255.0
    cx0, cy0, cx1, cy1 = content_box
    cam_crop = cam_canvas[cy0:cy1, cx0:cx1]

    orig_rgb = np.asarray(original.convert("RGB"), dtype=np.float32)
    orig_h, orig_w = orig_rgb.shape[:2]
    full_cam = np.zeros((orig_h, orig_w), dtype=np.float32)
    rx0, ry0, rx1, ry1 = roi_box
    if rx1 > rx0 and ry1 > ry0 and cam_crop.size > 0:
        resized_roi = np.asarray(
            Image.fromarray((np.clip(cam_crop, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").resize(
                (rx1 - rx0, ry1 - ry0), Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        ) / 255.0
        full_cam[ry0:ry1, rx0:rx1] = resized_roi

    # Restrained clinical colormap: transparent -> cyan (#38bdf8) -> amber (#f59e0b) -> coral (#fb7185)
    t = np.clip(full_cam, 0.0, 1.0)
    heat = np.zeros((orig_h, orig_w, 3), dtype=np.float32)
    low = t < 0.55
    s1 = np.clip(t / 0.55, 0.0, 1.0)
    s2 = np.clip((t - 0.55) / 0.45, 0.0, 1.0)
    heat[..., 0] = np.where(low, 56 + (245 - 56) * s1, 245 + (251 - 245) * s2)
    heat[..., 1] = np.where(low, 189 + (158 - 189) * s1, 158 + (113 - 158) * s2)
    heat[..., 2] = np.where(low, 248 + (11 - 248) * s1, 11 + (133 - 11) * s2)

    alpha = (np.clip((t - 0.16) / 0.84, 0.0, 1.0) * 0.58)[..., None]
    blended = np.clip(orig_rgb * (1.0 - alpha) + heat * alpha, 0.0, 255.0).astype(np.uint8)

    buf = BytesIO()
    Image.fromarray(blended, mode="RGB").save(buf, format="PNG", optimize=True)
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    import onnxruntime as ort

    HAS_ORT = True
except ImportError:  # pragma: no cover
    ort = None  # type: ignore[assignment]
    HAS_ORT = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class InferenceEngine:
    """Loads verified ONNX or PyTorch model once at startup; never fabricates predictions."""

    def __init__(
        self,
        model_dir: Path,
        clinical_content_dir: Path,
        *,
        model_cache_dir: Path | None = None,
        model_url: str | None = None,
        manifest_url: str | None = None,
    ) -> None:
        self.model_dir = model_dir
        self.clinical_content_dir = clinical_content_dir
        self.model_cache_dir = model_cache_dir or model_dir
        self.model_url = model_url
        self.manifest_url = manifest_url
        self._load_lock = threading.Lock()
        self.loaded = False
        self.runtime = "none"
        self.model_id: str | None = None
        self.classes: list[str] = ["CNV", "DME", "DRUSEN", "NORMAL"]
        self.image_size = 224
        self.input_height = 224
        self.input_width = 224
        self.preprocess_mode = "legacy_stretch"
        self.tta_hflip = False
        self.cam_enabled = False
        self.cam_head: dict[str, Any] | None = None
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.temperature = 1.0
        self.thresholds: dict[str, float] = {}
        self.ood_state: dict[str, Any] = {}
        self._ort_session: Any = None
        self._torch_model: Any = None
        self._urgency_map: dict[str, str] = {}
        self._load_urgency_map()

    def _load_urgency_map(self) -> None:
        cond_path = self.clinical_content_dir / "conditions.json"
        if cond_path.exists():
            data = json.loads(cond_path.read_text(encoding="utf-8"))
            self._urgency_map = {c["code"].upper(): c["urgency"] for c in data.get("conditions", [])}

    def _download_https(self, url: str, target: Path) -> None:
        parsed = urlparse(url)
        if parsed.scheme != "https":
            raise RuntimeError("Refusing non-HTTPS model download URL.")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.part")
        req = urllib.request.Request(url, headers={"User-Agent": "RetinaScope-API/2.0"})  # noqa: S310
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:  # noqa: S310
                tmp_path.write_bytes(resp.read())
            tmp_path.replace(target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _resolve_bundle_dir(self) -> Path:
        if (self.model_dir / "manifest.json").exists() and (self.model_dir / "model.onnx").exists():
            return self.model_dir
        if (self.model_dir / "best.pt").exists():
            return self.model_dir
        cached_manifest = self.model_cache_dir / "manifest.json"
        cached_onnx = self.model_cache_dir / "model.onnx"
        if cached_manifest.exists() and cached_onnx.exists():
            return self.model_cache_dir
        if self.manifest_url and self.model_url:
            self._download_https(self.manifest_url, cached_manifest)
            self._download_https(self.model_url, cached_onnx)
            return self.model_cache_dir
        return self.model_dir

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        with self._load_lock:
            if not self.loaded:
                self.load()

    def load(self) -> None:
        bundle_dir = self._resolve_bundle_dir()
        manifest_path = bundle_dir / "manifest.json"
        onnx_path = bundle_dir / "model.onnx"
        pt_path = bundle_dir / "best.pt"

        if manifest_path.exists() and onnx_path.exists() and HAS_ORT:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_sha = manifest.get("onnx_sha256")
            if expected_sha and sha256_file(onnx_path) != expected_sha:
                raise RuntimeError("ONNX model SHA-256 verification failed; refusing to load untrusted weights.")
            self.classes = [c.upper() for c in manifest["classes"]]
            if "input_height" in manifest and "input_width" in manifest:
                self.input_height = int(manifest["input_height"])
                self.input_width = int(manifest["input_width"])
            else:
                self.input_height, self.input_width = parse_hw(manifest["image_size"])
            self.image_size = self.input_height
            self.preprocess_mode = str(manifest.get("preprocess_mode", "legacy_stretch"))
            self.tta_hflip = bool(manifest.get("tta_hflip", False))
            self.cam_enabled = bool(manifest.get("cam_enabled", False)) and isinstance(manifest.get("cam_head"), dict)
            self.cam_head = manifest.get("cam_head") if self.cam_enabled else None
            self.mean = np.array(manifest.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
            self.std = np.array(manifest.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
            self.temperature = float(manifest.get("temperature", 1.0))
            self.thresholds = dict(manifest.get("thresholds", {}))
            self.ood_state = dict(manifest.get("ood_state", {}))
            self.model_id = str(manifest.get("model_id", "onnx_model"))
            self._ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self.runtime = "onnxruntime"
            self.loaded = True
            return

        if pt_path.exists() and HAS_TORCH:
            from ml.models.factory import RetinaClassifier

            ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = RetinaClassifier(
                timm_name=str(cfg["model"]["timm_name"]),
                num_classes=len(ckpt["classes"]),
                pretrained=False,
            )
            model.load_state_dict(ckpt["state_dict"])
            model.to(device).eval()
            self._torch_model = (model, device)
            self.classes = [c.upper() for c in ckpt["classes"]]
            if "input_height" in ckpt and "input_width" in ckpt:
                self.input_height = int(ckpt["input_height"])
                self.input_width = int(ckpt["input_width"])
            else:
                self.input_height, self.input_width = parse_hw(ckpt["image_size"])
            self.image_size = self.input_height
            self.preprocess_mode = str(ckpt.get("preprocess_mode", "legacy_stretch"))
            self.tta_hflip = False
            self.temperature = float(ckpt.get("temperature", 1.0))
            self.thresholds = dict(ckpt.get("thresholds", {}))
            self.ood_state = dict(ckpt.get("ood_state", {}))
            self.model_id = str(cfg.get("experiment_name", "pytorch_model"))
            self.runtime = f"pytorch-{device.type}"
            self.loaded = True

    def _preprocess_with_meta(
        self, image: Image.Image
    ) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int]]:
        prepared, roi_box, content_box = preprocess_oct_pil_with_meta(
            image, (self.input_height, self.input_width), mode=self.preprocess_mode
        )
        arr = np.asarray(prepared, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32), roi_box, content_box

    def predict(self, image: Image.Image, include_gradcam: bool = True) -> dict[str, Any]:
        if not self.loaded:
            raise RuntimeError("MODEL_NOT_LOADED")

        t0 = time.perf_counter()
        x, roi_box, content_box = self._preprocess_with_meta(image)
        gradcam_data_url: str | None = None
        fmap_avg: np.ndarray | None = None

        if self._ort_session is not None:
            if self.cam_enabled and self.cam_head is not None and include_gradcam:
                logits_raw, fmap_raw = self._ort_session.run(["logits", "fmap"], {"input": x})
                logits = logits_raw[0]
                fmap_avg = fmap_raw[0]
                if self.tta_hflip:
                    x_flip = np.ascontiguousarray(x[:, :, :, ::-1])
                    logits_f, fmap_f = self._ort_session.run(["logits", "fmap"], {"input": x_flip})
                    logits = 0.5 * (logits + logits_f[0])
                    fmap_avg = 0.5 * (fmap_avg + fmap_f[0][:, :, ::-1])
            else:
                logits = self._ort_session.run(["logits"], {"input": x})[0][0]
                if self.tta_hflip:
                    x_flip = np.ascontiguousarray(x[:, :, :, ::-1])
                    logits_flip = self._ort_session.run(["logits"], {"input": x_flip})[0][0]
                    logits = 0.5 * (logits + logits_flip)
        elif self._torch_model is not None and HAS_TORCH:
            model, device = self._torch_model
            tensor = torch.from_numpy(x).to(device)
            with torch.no_grad():
                t_logits = model(tensor)
                if self.tta_hflip:
                    t_logits = 0.5 * (t_logits + model(torch.flip(tensor, dims=[3])))
                logits = t_logits.float().cpu().numpy()[0]
            if include_gradcam:
                from ml.models.explainability import generate_gradcam_heatmap, render_overlay_image

                try:
                    heatmap, _ = generate_gradcam_heatmap(model, tensor)
                    overlay = render_overlay_image(image, heatmap)
                    buf = BytesIO()
                    overlay.save(buf, format="PNG")
                    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                    gradcam_data_url = f"data:image/png;base64,{b64}"
                except ValueError:
                    gradcam_data_url = None
        else:  # pragma: no cover
            raise RuntimeError("MODEL_NOT_LOADED")

        scaled = logits / max(0.1, self.temperature)
        exp = np.exp(scaled - scaled.max())
        probs = exp / exp.sum()
        pred_idx = int(probs.argmax())
        pred_class = self.classes[pred_idx]
        prob_map = {cls: round(float(p), 5) for cls, p in zip(self.classes, probs, strict=True)}

        if fmap_avg is not None and self.cam_head is not None and include_gradcam:
            gradcam_data_url = _render_cam_overlay_data_url(
                image,
                fmap_avg,
                self.cam_head,
                pred_idx,
                roi_box,
                content_box,
                (self.input_height, self.input_width),
            )

        # OOD checks via free energy and predictive entropy
        energy = float(-self.temperature * (scaled.max() + np.log(np.exp(scaled - scaled.max()).sum())))
        entropy = float(-(np.clip(probs, 1e-12, 1.0) * np.log(np.clip(probs, 1e-12, 1.0))).sum())
        ood_reasons: list[str] = []
        e_thr = self.ood_state.get("energy_threshold")
        h_thr = self.ood_state.get("entropy_threshold")
        if e_thr is not None and energy > float(e_thr):
            ood_reasons.append("high_energy_score")
        if h_thr is not None and entropy > float(h_thr):
            ood_reasons.append("high_predictive_entropy")

        # Recall-first urgent referral alert
        referral_alert = any(
            cls in ("CNV", "DME", "RVO") and prob_map.get(cls, 0.0) >= float(self.thresholds.get(cls, 0.35))
            for cls in self.classes
        )
        urgency = self._urgency_map.get(pred_class, "monitor")
        if referral_alert and urgency == "routine":
            urgency = "prompt"

        return {
            "model_id": self.model_id or "unknown",
            "runtime": self.runtime,
            "predicted_class": pred_class,
            "confidence": round(float(probs[pred_idx]), 5),
            "probabilities": prob_map,
            "temperature": round(self.temperature, 4),
            "urgency": urgency,
            "referral_alert": referral_alert,
            "ood": {
                "is_ood": len(ood_reasons) > 0,
                "reasons": ood_reasons,
                "energy_score": round(energy, 4),
                "entropy": round(entropy, 4),
                "mahalanobis_distance": None,
            },
            "gradcam_overlay_data_url": gradcam_data_url,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
