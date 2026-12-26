"""Versioned v1 REST endpoints for RetinaScope AI."""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from app.core.config import get_settings
from app.core.security import decode_and_validate_image
from app.schemas.contracts import (
    HealthResponse,
    ImageInspectResponse,
    PredictionResponse,
    ReportRequest,
)
from app.services.reports import build_research_pdf
from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from fastapi.responses import Response

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

router = APIRouter(prefix="/v1", tags=["v1"])


def _load_json(path_name: str) -> dict[str, Any]:
    settings = get_settings()
    path = settings.clinical_content_dir / path_name
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Missing content file: {path_name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _disclaimer() -> str:
    try:
        return str(_load_json("conditions.json").get("global_disclaimer", ""))
    except HTTPException:
        return "Research and educational use only — not a medical diagnosis."


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    settings = get_settings()
    engine = request.app.state.engine
    if not engine.loaded:
        try:
            engine.ensure_loaded()
        except Exception:
            logging.getLogger("retinascope.api").exception("Deferred model load failed")
    cuda_ok = bool(HAS_TORCH and torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        cuda_available=cuda_ok,
        gpu_name=gpu_name,
        model_loaded=bool(engine.loaded),
        active_model_id=engine.model_id,
        disclaimer=_disclaimer(),
    )


@router.get("/ready")
async def readiness(request: Request) -> dict[str, Any]:
    engine = request.app.state.engine
    return {
        "ready": True,
        "inference_model_loaded": bool(engine.loaded),
        "runtime": engine.runtime,
        "model_id": engine.model_id,
    }


@router.get("/clinical/conditions")
async def get_conditions() -> dict[str, Any]:
    return _load_json("conditions.json")


@router.get("/benchmarks")
async def get_benchmarks() -> dict[str, Any]:
    """How the model did on scans it had never seen: the same numbers as the website's Results page."""
    return {"results": _load_json("results.json"), "disclaimer": _disclaimer()}


@router.post("/inspect", response_model=ImageInspectResponse)
async def inspect_oct_image(file: UploadFile = File(...)) -> ImageInspectResponse:
    settings = get_settings()
    raw = await file.read(settings.max_upload_bytes + 1)
    _, meta = decode_and_validate_image(raw, settings.max_upload_bytes, settings.max_image_pixels)
    return ImageInspectResponse(
        request_id=str(uuid.uuid4()),
        disclaimer=_disclaimer(),
        **meta,
    )


@router.post("/analyze", response_model=PredictionResponse)
async def analyze_oct_image(
    request: Request,
    file: UploadFile = File(...),
    include_gradcam: bool = True,
) -> PredictionResponse:
    settings = get_settings()
    raw = await file.read(settings.max_upload_bytes + 1)
    rgb, meta = decode_and_validate_image(raw, settings.max_upload_bytes, settings.max_image_pixels)

    engine = request.app.state.engine
    if not engine.loaded:
        try:
            engine.ensure_loaded()
        except Exception:
            logging.getLogger("retinascope.api").exception("Deferred model load failed")
    if not engine.loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "MODEL_NOT_TRAINED",
                "message": (
                    "No trained PyTorch/ONNX checkpoint is mounted yet in artifacts/active. "
                    "Your image passed in-memory security and quality checks; train or mount a verified "
                    "checkpoint (see docs/CLOUD_TRAINING_GUIDE.md) to enable live predictions."
                ),
                "image_metadata": meta,
                "disclaimer": _disclaimer(),
            },
        )

    result = engine.predict(rgb, include_gradcam=include_gradcam)
    if not meta["quality"]["likely_grayscale_oct"]:
        result["ood"]["is_ood"] = True
        result["ood"]["reasons"].append("not_a_grayscale_scan")
    request.app.state.inference_counter.inc()
    return PredictionResponse(
        request_id=str(uuid.uuid4()),
        image_metadata=meta,
        disclaimer=_disclaimer(),
        **result,
    )


@router.post("/report/pdf")
async def export_pdf_report(payload: ReportRequest) -> Response:
    pdf_bytes = build_research_pdf(payload, _disclaimer())
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="retinascope-research-summary.pdf"',
            "Cache-Control": "no-store",
        },
    )
