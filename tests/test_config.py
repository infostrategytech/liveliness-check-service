import pytest
from pydantic import ValidationError
from app.core.config import Settings


def test_defaults():
    config = Settings()
    assert config.FACE_DETECTOR_MODEL_PATH.name == "face_detector.tflite"
    assert config.FACE_LANDMARKER_MODEL_PATH.name == "face_landmarker.task"


def test_environment_override(monkeypatch):
    monkeypatch.setenv("TARGET_INFERENCE_FPS", "15")
    assert Settings().TARGET_INFERENCE_FPS == 15


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_invalid_confidence(value):
    with pytest.raises(ValidationError):
        Settings(MIN_FACE_DETECTION_CONFIDENCE=value)
