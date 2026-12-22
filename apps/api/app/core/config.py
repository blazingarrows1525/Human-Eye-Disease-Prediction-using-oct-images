"""Environment-driven configuration using Pydantic Settings v2."""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

API_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[4] if len(Path(__file__).resolve().parents) > 4 else API_ROOT
LOCAL_DATA_DIR = API_ROOT / "app" / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RETINASCOPE_", env_file=".env", extra="ignore")

    app_name: str = "RetinaScope AI Inference API"
    app_version: str = "3.1.0"
    environment: str = "development"
    allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000,https://retinascope-ai.vercel.app"
    max_upload_bytes: int = 15 * 1024 * 1024  # 15 MB
    max_image_pixels: int = 40_000_000
    rate_limit_per_minute: int = 60
    model_dir: Path = REPO_ROOT / "artifacts" / "active"
    model_cache_dir: Path = Path(tempfile.gettempdir()) / "retinascope_model"
    model_url: str | None = None
    manifest_url: str | None = None
    clinical_content_dir: Path = (
        LOCAL_DATA_DIR if LOCAL_DATA_DIR.exists() else REPO_ROOT / "packages" / "clinical-content"
    )

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
