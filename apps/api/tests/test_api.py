"""Hardening, contract, and security tests for RetinaScope AI FastAPI backend."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from app.core.config import get_settings
from app.core.security import SlidingWindowRateLimiter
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
        assert "camera=()" in r.headers["permissions-policy"]
        assert "disclaimer" in r.json()

        conds = client.get("/v1/clinical/conditions")
        assert conds.status_code == 200
        assert len(conds.json()["conditions"]) >= 4

        bench = client.get("/v1/benchmarks")
        assert bench.status_code == 200
        assert [test["id"] for test in bench.json()["results"]["tests"]] == ["kermany", "octdl", "octid"]


def test_the_site_the_api_and_the_shared_folder_hold_the_same_content() -> None:
    root = Path(__file__).parents[3]
    api, web = root / "apps/api/app/data", root / "apps/web/src/data"
    shared = root / "packages/clinical-content"
    assert (api / "results.json").read_bytes() == (web / "results.json").read_bytes()
    assert (api / "conditions.json").read_bytes() == (web / "conditions.json").read_bytes()
    assert (api / "conditions.json").read_bytes() == (shared / "conditions.json").read_bytes()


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
        assert data["confidence"] < 0.8  # untrained weights cannot be sure, and the API has to say so
        assert data["ood"]["is_ood"] is True
        assert data["ood"]["reasons"] == ["low_confidence"]
        engine.min_confidence = 0.0
        sure = client.post("/v1/analyze", files={"file": ("scan.png", _make_oct_png_bytes(), "image/png")})
        assert sure.json()["ood"] == {**data["ood"], "is_ood": False, "reasons": []}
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


def test_heat_fades_out_where_the_model_stopped_reading() -> None:
    from app.services.inference import _render_cam_overlay_data_url

    evenly_hot = np.zeros((2, 8, 16), dtype=np.float32)
    evenly_hot[0] = 1.0
    head = {"ln_weight": [1.0, 1.0], "ln_bias": [0.0, 0.0], "cls_weight": [[1.0, -1.0]]}
    crop, inside_input = (0, 150, 800, 450), (0, 32, 512, 224)
    url = _render_cam_overlay_data_url(
        Image.new("RGB", (800, 600)), evenly_hot, head, 0, crop, inside_input, (256, 512)
    )
    overlay = Image.open(BytesIO(base64.b64decode(url.split(",")[1])))
    down_the_middle = np.asarray(overlay)[:, 400, 0].astype(int)
    assert down_the_middle[300] > 120, "the crop itself must stay lit"
    assert down_the_middle[[0, 599]].max() < 10, "nothing far outside the crop may light up"
    assert np.abs(np.diff(down_the_middle)).max() < 10, "the edge must be a fade, not a line"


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
            "best_val_macro_f1": 0.0,
        },
        ckpt,
    )
    manifest = export_onnx(ckpt, tmp_path / "cam_bundle", tta_hflip=True, include_cam=True)
    assert manifest["cam_enabled"] is True
    assert manifest["min_confidence"] == 0.8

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
        assert isinstance(url, str) and url.startswith("data:image/jpeg;base64,")

        # Serverless hosts cap a response at 4.5 MB, so a huge scan must not come back as a huge overlay.
        big = client.post("/v1/analyze", files={"file": ("scan.png", _make_oct_png_bytes((3000, 1200)), "image/png")})
        overlay = Image.open(BytesIO(base64.b64decode(big.json()["gradcam_overlay_data_url"].split(",")[1])))
        assert overlay.size == (1600, 640)

        # Visitors see which part of their picture the model read, so a bad cut can explain a bad answer.
        window = Image.new("RGB", (1000, 800), (60, 60, 66))
        window.paste(Image.open(BytesIO(_make_oct_png_bytes((512, 256)))), (200, 300))
        shot = BytesIO()
        window.save(shot, format="PNG")
        left, top, right, bottom = client.post(
            "/v1/analyze", files={"file": ("window.png", shot.getvalue(), "image/png")}
        ).json()["crop"]
        assert 0.2 <= left <= 0.24  # the scan fades to black on this side
        assert right == pytest.approx(0.712, abs=0.01)
        assert 0.36 <= top < bottom <= 0.71

        photo = client.post(
            "/v1/analyze", files={"file": ("cat.png", _make_oct_png_bytes((512, 256), color=True), "image/png")}
        )
        assert photo.json()["ood"]["is_ood"] is True
        assert "not_a_grayscale_scan" in photo.json()["ood"]["reasons"]


@pytest.mark.parametrize("text", ["IOP < 21 & stable <b", '<img src="http://127.0.0.1:9/x" width="9" height="9"/>'])
def test_report_prints_visitor_text_as_text(text: str) -> None:
    payload = {"predicted_class": "CNV", "confidence": 0.9, "probabilities": {"CNV": 0.9}, "model_id": text}
    with TestClient(create_app()) as client:
        pdf = client.post("/v1/report/pdf", json={**payload, "case_label": text, "notes": text, "unsure": True})
        assert pdf.status_code == 200
        assert pdf.content.startswith(b"%PDF")


def test_report_refuses_an_endless_table() -> None:
    payload = {"predicted_class": "CNV", "confidence": 0.9, "model_id": "m"}
    with TestClient(create_app()) as client:
        res = client.post("/v1/report/pdf", json={**payload, "probabilities": {str(i): 0.0 for i in range(5000)}})
        assert res.status_code == 422


def test_accepts_webp_scans() -> None:
    buf = BytesIO()
    Image.open(BytesIO(_make_oct_png_bytes())).save(buf, format="WEBP")
    with TestClient(create_app()) as client:
        res = client.post("/v1/inspect", files={"file": ("scan.webp", buf.getvalue(), "image/webp")})
        assert res.status_code == 200
        assert res.json()["format"] == "WEBP"
        fake = client.post("/v1/inspect", files={"file": ("a.webp", b"RIFF\x00\x00\x00\x00WAVEfmt ", "image/webp")})
        assert fake.status_code == 415


def test_every_upload_route_is_rate_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETINASCOPE_RATE_LIMIT_PER_MINUTE", "2")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            files = {"file": ("scan.png", _make_oct_png_bytes(), "image/png")}
            assert [client.post("/v1/inspect", files=files).status_code for _ in range(3)] == [200, 200, 429]
            assert client.get("/v1/health").status_code == 200
    finally:
        get_settings.cache_clear()


def test_rate_limiter_forgets_idle_visitors(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr("app.core.security.time.monotonic", lambda: now[0])
    limiter = SlidingWindowRateLimiter(limit_per_minute=5)
    for visitor in range(limiter.MAX_VISITORS):
        limiter.allow(str(visitor))
    now[0] = 61.0
    assert limiter.allow("newcomer") == (True, 0)
    assert len(limiter._hits) == 1


def test_broken_upload_is_offered_to_no_other_decoder():
    """Pillow tries every decoder it knows on a file it can't read, and rare decoders are where its holes are."""
    offered = []

    def trap(fp, filename):
        offered.append(filename)
        raise SyntaxError("not mine")

    Image.register_open("TRAP", trap)
    try:
        with TestClient(create_app()) as client:
            response = client.post("/v1/inspect", files={"file": ("scan.tif", b"II*\x00" + bytes(200))})
    finally:
        Image.ID.remove("TRAP")
        del Image.OPEN["TRAP"]
    assert response.status_code == 400
    assert offered == []
