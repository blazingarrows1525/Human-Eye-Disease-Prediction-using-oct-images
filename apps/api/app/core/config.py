"""Environment-driven configuration using Pydantic Settings v2."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[4]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RETINASCOPE_", env_file=".env", extra="ignore")

    app_name: str = "RetinaScope AI Inference API"
    app_version: str = "2.0.0"
    environment: str = "development"
    allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    max_upload_bytes: int = 15 * 1024 * 1024  # 15 MB
    max_image_pixels: int = 40_000_000
    rate_limit_per_minute: int = 60
    model_dir: Path = REPO_ROOT / "artifacts" / "active"
    clinical_content_dir: Path = REPO_ROOT / "packages" / "clinical-content"

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
