"""Application-wide settings loaded from environment variables / .env."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NEURALROUTE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "development"
    log_level: str = "INFO"
    random_seed: int = 42

    # Intentional: the service must accept traffic on all interfaces inside
    # its container (ADR-009); network exposure is controlled by the
    # container/orchestrator, not the app.
    api_host: str = "0.0.0.0"  # nosec B104
    api_port: int = 8000
    request_timeout_seconds: float = 10.0
    # A model's calls older than this no longer count towards its error rate.
    health_max_age_seconds: float = Field(300.0, gt=0)

    database_url: str | None = None
    redis_url: str | None = None

    evidence_dir: str = "evidence"
    datasets_dir: str = "datasets"
    experiments_dir: str = "experiments"


def get_settings() -> Settings:
    return Settings()
