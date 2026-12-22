"""Upload hardening, magic-byte validation, EXIF stripping, and rate limiting."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from io import BytesIO
from typing import Any

import numpy as np
from fastapi import HTTPException, Request, status
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response

# The first bytes of the only formats we accept, under Pillow's names for them
MAGIC_SIGNATURES: tuple[tuple[str, bytes], ...] = (
    ("jpeg", b"\xff\xd8\xff"),
    ("png", b"\x89PNG\r\n\x1a\n"),
    ("bmp", b"BM"),
    ("tiff", b"II*\x00"),
    ("tiff", b"MM\x00*"),
)


def detect_magic_format(data: bytes) -> str | None:
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    for fmt, sig in MAGIC_SIGNATURES:
        if data.startswith(sig):
            return fmt
    return None


def decode_and_validate_image(
    raw_bytes: bytes,
    max_bytes: int,
    max_pixels: int,
) -> tuple[Image.Image, dict[str, Any]]:
    """Validate and decode image purely in memory (zero temp-file writes)."""
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="This file is empty.")
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"This file is larger than {max_bytes // (1024 * 1024)} MB.",
        )

    detected_fmt = detect_magic_format(raw_bytes)
    if detected_fmt is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="This file isn't an image the reader can open. Use a JPEG, PNG, WebP, TIFF or BMP.",
        )

    Image.MAX_IMAGE_PIXELS = max_pixels
    only = [detected_fmt]  # or Pillow would offer a broken file to every decoder it has
    try:
        with Image.open(BytesIO(raw_bytes), formats=only) as probe:
            probe.verify()
        with Image.open(BytesIO(raw_bytes), formats=only) as img:
            width, height = img.size
            if width * height > max_pixels:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="This image has too many pixels. Export it at a smaller size.",
                )
            if width < 64 or height < 64:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="This image is too small to read. It needs at least 64 by 64 pixels.",
                )
            orig_format = (img.format or detected_fmt).upper()
            orig_mode = img.mode
            # Transpose using EXIF, then re-materialize RGB pixels without metadata/EXIF
            clean = ImageOps.exif_transpose(img).convert("RGB")
            rgb = Image.fromarray(np.asarray(clean, dtype=np.uint8))
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="This image has too many pixels. Export it at a smaller size.",
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This image is damaged or incomplete, so it couldn't be opened.",
        ) from exc

    quality = assess_oct_quality(rgb)
    metadata = {
        "format": orig_format,
        "mode": orig_mode,
        "width": width,
        "height": height,
        "size_bytes": len(raw_bytes),
        "quality": quality,
    }
    return rgb, metadata


def assess_oct_quality(rgb: Image.Image) -> dict[str, Any]:
    """Compute lightweight non-diagnostic image checks (grayscale coherence, contrast, brightness)."""
    arr = np.asarray(rgb.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    gray = arr.mean(axis=2)
    channel_spread = float(np.mean(np.max(arr, axis=2) - np.min(arr, axis=2)))
    contrast_std = float(gray.std())
    mean_luminance = float(gray.mean())
    dark_ratio = float((gray < 0.08).mean())

    warnings: list[str] = []
    if channel_spread > 0.08:
        warnings.append("Image has noticeable color saturation; clinical SD-OCT B-scans are typically grayscale.")
    if contrast_std < 0.06:
        warnings.append("Very low image contrast detected; scan may be blank, fogged, or washed out.")
    if mean_luminance > 0.85:
        warnings.append("Excessive overall brightness; scan may be overexposed.")

    return {
        "mean_luminance": round(mean_luminance, 4),
        "contrast_std": round(contrast_std, 4),
        "dark_background_ratio": round(dark_ratio, 4),
        "color_saturation_spread": round(channel_spread, 4),
        "likely_grayscale_oct": channel_spread <= 0.08 and contrast_std >= 0.06,
        "warnings": warnings,
    }


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter (use Redis in multi-replica prod)."""

    MAX_VISITORS = 10_000  # beyond this, forget anyone who has been quiet for a minute

    def __init__(self, limit_per_minute: int) -> None:
        self.limit = max(1, limit_per_minute)
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            if len(self._hits) >= self.MAX_VISITORS:
                for idle in [k for k, hits in self._hits.items() if not hits or hits[-1] < cutoff]:
                    del self._hits[idle]
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.limit:
                retry_after = max(1, int(60.0 - (now - q[0])))
                return False, retry_after
            q.append(now)
            return True, 0


UPLOAD_ROUTES = ("/v1/analyze", "/v1/inspect", "/v1/report")


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, limiter: SlidingWindowRateLimiter) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.limiter = limiter

    async def dispatch(self, request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        if request.url.path.startswith(UPLOAD_ROUTES):
            client_ip = request.client.host if request.client else "unknown"
            allowed, retry_after = self.limiter.allow(client_ip)
            if not allowed:
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": f"Too many scans in a minute. Try again in {retry_after} seconds."},
                    headers={"Retry-After": str(retry_after)},
                )

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if request.url.path.startswith(UPLOAD_ROUTES):
            response.headers["Cache-Control"] = "no-store"
        return response
