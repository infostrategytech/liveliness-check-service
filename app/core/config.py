from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):

    APP_NAME: str = "Liveness Check Service"

    # Model paths
    FACE_DETECTOR_MODEL_PATH: Path = (
        BASE_DIR / "models" / "face_detector.tflite"
    )

    FACE_LANDMARKER_MODEL_PATH: Path = (
        BASE_DIR / "models" / "face_landmarker.task"
    )

    # Model confidence thresholds
    MIN_FACE_DETECTION_CONFIDENCE: float = Field(default=0.5, ge=0, le=1)
    MIN_FACE_PRESENCE_CONFIDENCE: float = Field(default=0.5, ge=0, le=1)
    MIN_FACE_TRACKING_CONFIDENCE: float = Field(default=0.5, ge=0, le=1)

    # Performance configuration
    TARGET_INFERENCE_FPS: int = Field(default=10, gt=0)


settings = Settings()
