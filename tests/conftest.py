"""Shared fixtures. Unit tests use fakes; integration tests build the real app around a ServiceContainer."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from liveness_service.api.container import ServiceContainer
from liveness_service.config.settings import Settings, get_settings
from liveness_service.main import create_app
from liveness_service.registry.model_registry import ModelRegistry

SERVICE_KEY = "test-service-key"


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        CAPTURE_STORE_DIR=tmp_path / "captures",
        PREDICTION_LOG_PATH=tmp_path / "predictions.jsonl",
        ARTIFACTS_DIR=tmp_path / "artifacts",
        SERVICE_API_KEYS=SecretStr(f"old-key,{SERVICE_KEY}"),
        ENABLE_LOCAL_CAPTURE_API=True,
        WARMUP_ON_STARTUP=False,
    )


@pytest.fixture
def make_client(test_settings):
    """make_client(**overrides) -> (TestClient, ServiceContainer). Overrides replace container components."""
    clients = []

    def _make(**overrides):
        container = ServiceContainer(test_settings, **overrides)
        client = TestClient(create_app(test_settings, container))
        client.__enter__()  # runs the app lifespan, so shutdown closes the container's models
        clients.append(client)
        return client, container

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


def registry_has(*keys: str) -> bool:
    reg = ModelRegistry.load(get_settings().MODEL_REGISTRY_PATH)
    return all(k in reg.specs and reg.path_for(reg.specs[k]).is_file() for k in keys)


def requires_models(*keys: str):
    return pytest.mark.skipif(not registry_has(*keys), reason=f"models not installed: {', '.join(keys)}")


@pytest.fixture
def real_container():
    container = ServiceContainer(Settings(_env_file=None))
    yield container
    container.close()
