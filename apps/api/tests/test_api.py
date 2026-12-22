"""Hardening, contract, and security tests for RetinaScope AI FastAPI backend."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from app.main import create_app
from app.services.inference import InferenceEngine
from fastapi.testclient import TestClient
from PIL import Image

from ml.export import export_onnx
from ml.models.factory import RetinaClassifier


def _make_oct_png_bytes(size: tuple[int, int] = (256, 256), color: bool = False) -> bytes:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    band = np.linspace(0, 220, size[0], dtype=np.uint8)
    arr[100:140, :, :] = band[None, :, None]
    if color:
        arr[:, :, 0] = 240
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_health_conditions_benchmarks_and_headers() -> None:
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/v1/health")
        assert r.status_code == 200
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["x-frame-options"] == "DENY"
        assert "disclaimer" in r.json()

        conds = client.get("/v1/clinical/conditions")
        assert conds.status_code == 200
        assert len(conds.json()["conditions"]) >= 4

        bench = client.get("/v1/benchmarks")
        assert bench.status_code == 200
        assert bench.json()["legacy_audit_baseline"]["test_summary"]["diseased_cleared_as_normal"] == 235


def test_rejects_spoofed_and_tiny_uploads() -> None:
    app = create_app()
    with TestClient(app) as client:
        bad = client.post("/v1/inspect", files={"file": ("../../etc/passwd.png", b"not an image", "image/png")})
        assert bad.status_code == 415

        tiny = client.post("/v1/inspect", files={"file": ("tiny.png", _make_oct_png_bytes((16, 16)), "image/png")})
        assert tiny.status_code == 400


def test_inspect_detects_color_warning_and_analyze_honest_503() -> None:
    app = create_app()
    with TestClient(app) as client:
        gray = client.post("/v1/inspect", files={"file": ("scan.png", _make_oct_png_bytes(color=False), "image/png")})
        assert gray.status_code == 200
        assert gray.json()["quality"]["likely_grayscale_oct"] is True

        color = client.post("/v1/inspect", files={"file": ("cat.png", _make_oct_png_bytes(color=True), "image/png")})
        assert color.status_code == 200
        assert color.json()["quality"]["likely_grayscale_oct"] is False
        assert len(color.json()["quality"]["warnings"]) >= 1

        # Without mounted trained weights, API must honestly return 503 (never fake a diagnosis)
        res = client.post("/v1/analyze", files={"file": ("scan.png", _make_oct_png_bytes(), "image/png")})
        if not app.state.engine.loaded:
            assert res.status_code == 503
            assert res.json()["detail"]["code"] == "MODEL_NOT_TRAINED"


def test_real_onnx_inference_and_pdf_export(tmp_path: Path) -> None:
    model = RetinaClassifier(timm_name="mobilenetv3_large_100", num_classes=4, pretrained=False)
    ckpt = tmp_path / "best.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {"experiment_name": "test_onnx_bundle", "model": {"timm_name": "mobilenetv3_large_100"}},
            "classes": ["CNV", "DME", "DRUSEN", "NORMAL"],
            "image_size": 224,
            "temperature": 1.2,
            "thresholds": {"CNV": 0.35, "DME": 0.35, "DRUSEN": 0.5, "NORMAL": 0.5},
            "ood_state": {"energy_threshold": 99.0, "entropy_threshold": 99.0},
            "best_val_macro_f1": 0.0,
        },
        ckpt,
    )
    export_onnx(ckpt, tmp_path / "bundle")

    app = create_app()
    with TestClient(app) as client:
        engine = InferenceEngine(tmp_path / "bundle", app.state.engine.clinical_content_dir)
        engine.load()
        assert engine.loaded is True
        app.state.engine = engine

        pred = client.post("/v1/analyze", files={"file": ("scan.png", _make_oct_png_bytes(), "image/png")})
        assert pred.status_code == 200
        data = pred.json()
        assert data["runtime"] == "onnxruntime"
        assert abs(sum(data["probabilities"].values()) - 1.0) < 1e-2
        assert pred.headers["cache-control"] == "no-store"

        pdf = client.post(
            "/v1/report/pdf",
            json={
                "case_label": "Unit Test Case",
                "predicted_class": data["predicted_class"],
                "confidence": data["confidence"],
                "probabilities": data["probabilities"],
                "model_id": data["model_id"],
                "is_demo_preview": True,
            },
        )
        assert pdf.status_code == 200
        assert pdf.headers["content-type"] == "application/pdf"
        assert pdf.content.startswith(b"%PDF")


def test_onnx_cam_overlay_rendering(tmp_path: Path) -> None:
    model = RetinaClassifier(timm_name="convnext_atto", num_classes=4, pretrained=False)
    ckpt = tmp_path / "best_cam.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {"experiment_name": "test_cam_bundle", "model": {"timm_name": "convnext_atto"}},
            "classes": ["CNV", "DME", "DRUSEN", "NORMAL"],
            "image_size": [128, 256],
            "input_height": 128,
            "input_width": 256,
            "preprocess_mode": "retinal_roi_letterbox",
            "temperature": 1.0,
            "thresholds": {"CNV": 0.35, "DME": 0.35, "DRUSEN": 0.5, "NORMAL": 0.5},
            "ood_state": {"energy_threshold": 99.0, "entropy_threshold": 99.0},
            "best_val_macro_f1": 0.0,
        },
        ckpt,
    )
    manifest = export_onnx(ckpt, tmp_path / "cam_bundle", tta_hflip=True, include_cam=True)
    assert manifest["cam_enabled"] is True

    app = create_app()
    with TestClient(app) as client:
        engine = InferenceEngine(tmp_path / "cam_bundle", app.state.engine.clinical_content_dir)
        engine.load()
        assert engine.cam_enabled is True
        app.state.engine = engine

        pred = client.post(
            "/v1/analyze?include_gradcam=true",
            files={"file": ("scan.png", _make_oct_png_bytes((512, 256)), "image/png")},
        )
        assert pred.status_code == 200
        url = pred.json()["gradcam_overlay_data_url"]
        assert isinstance(url, str) and url.startswith("data:image/png;base64,")
