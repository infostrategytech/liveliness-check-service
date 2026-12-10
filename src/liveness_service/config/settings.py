"""Application settings, loaded from environment variables and an optional .env file."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _project_root() -> Path:
    env = os.environ.get("LIVENESS_PROJECT_ROOT")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[3]


PROJECT_ROOT = _project_root()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    APP_NAME: str = "Liveness Check Service"
    ENVIRONMENT: str = Field(default="dev", pattern="^(dev|staging|prod)$")
    LOG_LEVEL: str = "INFO"
    LOG_JSON: bool = False

    # Paths
    PROJECT_ROOT: Path = PROJECT_ROOT
    MODEL_REGISTRY_PATH: Path = PROJECT_ROOT / "configs" / "models.yaml"
    RELEASE_GATES_PATH: Path = PROJECT_ROOT / "configs" / "release_gates.yaml"
    WEB_DIR: Path = PROJECT_ROOT / "web"
    ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
    ONNX_PROVIDERS: str = "CPUExecutionProvider"  

    # Frame assessment
    MIN_FACE_DETECTION_CONFIDENCE: float = Field(default=0.5, ge=0, le=1)
    MIN_FACE_PRESENCE_CONFIDENCE: float = Field(default=0.5, ge=0, le=1)
    MIN_FACE_TRACKING_CONFIDENCE: float = Field(default=0.5, ge=0, le=1)
    TARGET_INFERENCE_FPS: int = Field(default=10, gt=0)

    # Passive PAD bands
    PAD_LIVE_THRESHOLD: float = Field(default=0.75, ge=0, le=1)
    PAD_SPOOF_THRESHOLD: float = Field(default=0.35, ge=0, le=1)

    # Active liveness policy
    LIVENESS_NUM_CHALLENGES: int = Field(default=3, ge=1, le=6)
    LIVENESS_SESSION_TTL_SEC: int = Field(default=600, ge=10, le=1800)
    LIVENESS_MAX_ATTEMPTS: int = Field(default=3, ge=1, le=10)
    LIVENESS_STEP_UP_RATE: float = Field(default=1.0, ge=0, le=1)  
    # Active evidence is measured by the server from uploaded frames.
    LIVENESS_ALLOW_CLIENT_TRACES: bool = False
    LIVENESS_MAX_FRAMES_PER_STEP: int = Field(default=45, ge=3, le=90)
    LIVENESS_MAX_CHALLENGE_FRAMES: int = Field(default=270, ge=3, le=540)
    LIVENESS_MAX_EVIDENCE_BYTES: int = Field(default=40 * 1024 * 1024, gt=0) 
    LIVENESS_MAX_STEP_DURATION_MS: int = Field(default=10_000, gt=0)
    LIVENESS_EXPOSE_DIAGNOSTICS: bool = False 

    # Uploads
    ENABLE_LOCAL_CAPTURE_API: bool = False
    ENABLE_DEMO_ENDPOINTS: bool = False  
    MAX_IMAGE_BYTES: int = Field(default=10 * 1024 * 1024, gt=0)

    # Face match
    FACE_EMBEDDER_MODEL_KEY: str = "face_embedder"
    FACE_MATCH_INCONCLUSIVE_MARGIN: float = Field(default=0.05, ge=0, le=0.5)
    FACE_MATCH_MAX_ID_PHOTO_BYTES: int = Field(default=2 * 1024 * 1024, gt=0)

    # Service security
    SERVICE_API_KEYS: SecretStr = SecretStr("")  
    ALLOW_UNAUTHENTICATED_DEV: bool = False
    RESULT_SIGNING_ALG: str = Field(default="ES256", pattern="^(ES256|HS256)$")
    RESULT_SIGNING_KEY_PATH: Optional[Path] = None
    RESULT_SIGNING_SECRET: SecretStr = SecretStr("")
    RESULT_SIGNING_KID: str = "ai-face-match-1"
    IDEMPOTENCY_TTL_SEC: int = Field(default=24 * 3600, gt=0)

    # Registered liveness flow
    ENABLE_REGISTERED_LIVENESS: bool = True
    REDIS_URL: SecretStr = SecretStr("")
    LIVENESS_REDIS_NAMESPACE: str = Field(default="liveness", pattern=r"^[a-zA-Z0-9_-]+$")
    LIVENESS_CALLBACK_URL: str = ""
    BACKEND_SESSION_JWKS_URL: str = ""
    BACKEND_SESSION_JWKS_PATH: Optional[Path] = None
    BACKEND_SESSION_ISSUER: str = "kyc-backend"
    BACKEND_SESSION_AUDIENCE: str = "liveness-ai"
    CAPTURE_RETENTION_SEC: Optional[int] = Field(default=30 * 24 * 60 * 60, gt=0)
    # CAPTURE_RETENTION_SEC: Optional[int] = Field(default=None, gt=0)

    # Capture storage
    CAPTURE_STORE_DIR: Path = PROJECT_ROOT / "captures"
    CAPTURE_ENCRYPTION_KEY: SecretStr = SecretStr("")

    # Monitoring
    PREDICTION_LOG_PATH: Optional[Path] = PROJECT_ROOT / "artifacts" / "predictions" / "decisions.jsonl"

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "prod"

    @property
    def onnx_providers(self) -> list[str]:
        return [p.strip() for p in self.ONNX_PROVIDERS.split(",") if p.strip()]

    @property
    def service_api_keys(self) -> list[str]:
        return [k.strip() for k in self.SERVICE_API_KEYS.get_secret_value().split(",") if k.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
