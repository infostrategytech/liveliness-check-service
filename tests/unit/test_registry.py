import hashlib

import pytest

from liveness_service.config.settings import Settings
from liveness_service.registry import ModelFetcher, ModelRegistry, ModelRegistryError

WEIGHTS = b"weights"
GOOD = hashlib.sha256(WEIGHTS).hexdigest()


def _registry(tmp_path, sha, commercial=True):
    (tmp_path / "models").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "models" / "m.onnx").write_bytes(WEIGHTS)
    path = tmp_path / "configs" / "models.yaml"
    path.write_text("models:\n  m:\n    version: v1\n    task: t\n    file: models/m.onnx\n"
                    f"    license: x\n    commercial_use: {str(commercial).lower()}\n    sha256: {sha or 'null'}\n")
    return ModelRegistry.load(path), path


def test_verifies_checksum(tmp_path):
    reg, _ = _registry(tmp_path, GOOD)
    assert reg.resolve("m", production=True)[1].name == "m.onnx"


def test_rejects_mismatch(tmp_path):
    reg, _ = _registry(tmp_path, "0" * 64)
    with pytest.raises(ModelRegistryError, match="Checksum"):
        reg.resolve("m", production=False)


def test_production_requires_pin(tmp_path):
    reg, _ = _registry(tmp_path, None)
    reg.resolve("m", production=False)
    with pytest.raises(ModelRegistryError, match="pinned"):
        reg.resolve("m", production=True)


def test_blocks_non_commercial_in_production(tmp_path):
    reg, _ = _registry(tmp_path, GOOD, commercial=False)
    with pytest.raises(ModelRegistryError, match="commercial"):
        reg.resolve("m", production=True)


def test_fetcher_pins_checksum(tmp_path):
    reg, path = _registry(tmp_path, None)
    [res] = ModelFetcher(reg, path).run(pin=True)
    assert res.status == "pinned" and GOOD in path.read_text()
    assert ModelRegistry.load(path).get("m").sha256 == GOOD


def test_project_registry_is_valid():
    reg = ModelRegistry.load(Settings(_env_file=None).MODEL_REGISTRY_PATH)
    assert {"face_detector", "face_landmarker", "occlusion_classifier", "face_embedder"} <= set(reg.specs)
    assert reg.get("face_embedder").commercial_use is False
    assert reg.get("pad_minifasnet_v2").params["scale"] == 2.7
