"""Strict Pydantic v2 schemas for RetinaScope AI API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    environment: str
    cuda_available: bool
    gpu_name: str | None = None
    model_loaded: bool
    active_model_id: str | None = None
    disclaimer: str


class ImageQualityReport(BaseModel):
    mean_luminance: float
    contrast_std: float
    dark_background_ratio: float
    color_saturation_spread: float
    likely_grayscale_oct: bool
    warnings: list[str] = Field(default_factory=list)


class ImageInspectResponse(BaseModel):
    request_id: str
    format: str
    mode: str
    width: int
    height: int
    size_bytes: int
    quality: ImageQualityReport
    disclaimer: str


class OODAssessment(BaseModel):
    is_ood: bool
    reasons: list[str] = Field(default_factory=list)
    energy_score: float | None = None
    entropy: float | None = None
    mahalanobis_distance: float | None = None


class PredictionResponse(BaseModel):
    request_id: str
    model_id: str
    runtime: str
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    temperature: float
    urgency: str
    referral_alert: bool
    ood: OODAssessment
    #: The part of the picture that the model read: left, top, right and bottom, from 0 to 1.
    crop: tuple[float, float, float, float]
    gradcam_overlay_data_url: str | None = None
    image_metadata: dict[str, Any]
    inference_ms: float
    disclaimer: str


class ReportRequest(BaseModel):
    case_label: str = Field(default="OCT scan", max_length=80)
    predicted_class: str = Field(max_length=24)
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(max_length=16)
    unsure: bool = False
    model_id: str = Field(max_length=80)
    is_demo_preview: bool = False
    notes: str | None = Field(default=None, max_length=600)
