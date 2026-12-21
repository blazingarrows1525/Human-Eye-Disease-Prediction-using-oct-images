"""Model registry runtime supporting ONNX (SHA-256 verified) and PyTorch checkpoints."""

from __future__ import annotations

import base64
import hashlib
import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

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

    def __init__(self, model_dir: Path, clinical_content_dir: Path) -> None:
        self.model_dir = model_dir
        self.clinical_content_dir = clinical_content_dir
        self.loaded = False
        self.runtime = "none"
        self.model_id: str | None = None
        self.classes: list[str] = ["CNV", "DME", "DRUSEN", "NORMAL"]
        self.image_size = 224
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

    def load(self) -> None:
        manifest_path = self.model_dir / "manifest.json"
        onnx_path = self.model_dir / "model.onnx"
        pt_path = self.model_dir / "best.pt"

        if manifest_path.exists() and onnx_path.exists() and HAS_ORT:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_sha = manifest.get("onnx_sha256")
            if expected_sha and sha256_file(onnx_path) != expected_sha:
                raise RuntimeError("ONNX model SHA-256 verification failed; refusing to load untrusted weights.")
            self.classes = [c.upper() for c in manifest["classes"]]
            self.image_size = int(manifest["image_size"])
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
            self.image_size = int(ckpt["image_size"])
            self.temperature = float(ckpt.get("temperature", 1.0))
            self.thresholds = dict(ckpt.get("thresholds", {}))
            self.ood_state = dict(ckpt.get("ood_state", {}))
            self.model_id = str(cfg.get("experiment_name", "pytorch_model"))
            self.runtime = f"pytorch-{device.type}"
            self.loaded = True

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        resized = image.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    def predict(self, image: Image.Image, include_gradcam: bool = True) -> dict[str, Any]:
        if not self.loaded:
            raise RuntimeError("MODEL_NOT_LOADED")

        t0 = time.perf_counter()
        x = self._preprocess(image)
        gradcam_data_url: str | None = None

        if self._ort_session is not None:
            logits = self._ort_session.run(["logits"], {"input": x})[0][0]
        elif self._torch_model is not None and HAS_TORCH:
            model, device = self._torch_model
            tensor = torch.from_numpy(x).to(device)
            with torch.no_grad():
                logits = model(tensor).float().cpu().numpy()[0]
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
