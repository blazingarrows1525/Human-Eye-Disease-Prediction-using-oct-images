"""FastAPI application entrypoint with lifespan model loading and hardened middleware."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest

from app.api.v1.routes import router as v1_router
from app.core.config import get_settings
from app.core.security import SecurityHeadersMiddleware, SlidingWindowRateLimiter
from app.services.inference import InferenceEngine

logging.basicConfig(level=logging.INFO, format='{"time":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}')
logger = logging.getLogger("retinascope.api")

INFERENCE_COUNT = Counter("retinascope_inferences_total", "Total successful OCT inferences served")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    engine = InferenceEngine(
        settings.model_dir,
        settings.clinical_content_dir,
        model_cache_dir=settings.model_cache_dir,
        model_url=settings.model_url,
        manifest_url=settings.manifest_url,
    )
    try:
        engine.load()
        logger.info("Inference engine initialized (loaded=%s, runtime=%s)", engine.loaded, engine.runtime)
    except Exception:
        logger.exception("Failed loading model weights; running in metadata-only degraded mode.")
    app.state.engine = engine
    app.state.inference_counter = INFERENCE_COUNT
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Hardened retinal OCT inference API with in-memory validation, "
            "OOD gating, Grad-CAM++, and PDF reporting."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    )
    app.add_middleware(SecurityHeadersMiddleware, limiter=SlidingWindowRateLimiter(settings.rate_limit_per_minute))

    @app.exception_handler(Exception)
    async def sanitized_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = str(uuid.uuid4())
        logger.exception("Unhandled API error request_id=%s path=%s", req_id, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error.", "request_id": req_id},
        )

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", tags=["root"])
    async def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "health": "/v1/health",
        }

    app.include_router(v1_router)
    return app


app = create_app()
