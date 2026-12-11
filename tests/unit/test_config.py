import pytest
from pydantic import ValidationError

from liveness_service.config.settings import Settings


def test_defaults_point_at_registry_and_configs():
    s = Settings(_env_file=None)
    assert s.MODEL_REGISTRY_PATH.name == "models.yaml" and s.MODEL_REGISTRY_PATH.parent.name == "configs"
    assert s.LIVENESS_SESSION_TTL_SEC == 600
    assert not s.is_production


def test_environment_override(monkeypatch):
    monkeypatch.setenv("TARGET_INFERENCE_FPS", "15")
    monkeypatch.setenv("SERVICE_API_KEYS", "a, b ,")
    s = Settings(_env_file=None)
    assert s.TARGET_INFERENCE_FPS == 15
    assert s.service_api_keys == ["a", "b"]


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_invalid_confidence(value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, MIN_FACE_DETECTION_CONFIDENCE=value)


def test_invalid_environment():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ENVIRONMENT="invalid")
