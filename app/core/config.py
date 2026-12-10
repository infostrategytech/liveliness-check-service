from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    APP_NAME: str = "Liveness Check Service"

    # MediaPipe model paths
    FACE_DETECTOR_MODEL_PATH: Path = BASE_DIR / "models" / "face_detector.tflite"
    FACE_LANDMARKER_MODEL_PATH: Path = BASE_DIR / "models" / "face_landmarker.task"

    # Occlusion classifier model paths
    OCCLUSION_FP32_MODEL_PATH: Path = BASE_DIR / "models" / "occlusion_fp32.onnx"
    OCCLUSION_INT8_MODEL_PATH: Path = BASE_DIR / "models" / "occlusion_int8.onnx"
    OCCLUSION_THRESHOLDS_PATH: Path = BASE_DIR / "models" / "thresholds.json"
    OCCLUSION_MODEL_VERSION: str = "occlusion_v1.0.0"

    # Passive Anti-Spoofing (MiniFASNet multi-scale ensemble, Apache-2.0)
    PAD_V2_MODEL_PATH: Path = BASE_DIR / "models" / "minifasnet_v2.onnx"
    PAD_V1SE_MODEL_PATH: Path = BASE_DIR / "models" / "minifasnet_v1se.onnx"
    PAD_LIVE_THRESHOLD: float = Field(default=0.75, ge=0, le=1)
    PAD_SPOOF_THRESHOLD: float = Field(default=0.35, ge=0, le=1)
    PAD_MODEL_VERSION: str = "pad_minifas_ensemble_v1.0.0"

    # MediaPipe confidence thresholds
    MIN_FACE_DETECTION_CONFIDENCE: float = Field(default=0.5, ge=0, le=1)
    MIN_FACE_PRESENCE_CONFIDENCE: float = Field(default=0.5, ge=0, le=1)
    MIN_FACE_TRACKING_CONFIDENCE: float = Field(default=0.5, ge=0, le=1)

    # Active liveness challenge policy
    LIVENESS_NUM_CHALLENGES: int = Field(default=3, ge=1, le=6)
    LIVENESS_SESSION_TTL_SEC: int = Field(default=60, ge=10, le=300)
    LIVENESS_MAX_ATTEMPTS: int = Field(default=3, ge=1, le=10)

    # Performance and upload limits
    ENABLE_LOCAL_CAPTURE_API: bool = False
    TARGET_INFERENCE_FPS: int = Field(default=10, gt=0)
    MAX_IMAGE_BYTES: int = Field(default=10 * 1024 * 1024, gt=0)


settings = Settings()
