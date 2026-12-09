"""Model registry: every model the service loads is declared in models/registry.yaml.

Each entry pins a file, version, SHA-256 checksum, source and licence. Loading a model goes through
`ModelRegistry.resolve`, which refuses unpinned or mismatched files and non-commercial licences in production.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


class ModelRegistryError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    version: str
    file: str
    task: str
    license: str
    commercial_use: bool
    sha256: Optional[str] = None
    source: Optional[str] = None
    archive_member: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=64)
def _cached_sha(path: str, mtime_ns: int, size: int) -> str:
    return sha256_file(Path(path))


class ModelRegistry:
    def __init__(self, specs: Dict[str, ModelSpec], root: Path):
        self.specs = specs
        self.root = root

    @classmethod
    def load(cls, path: Path) -> ModelRegistry:
        if not path.is_file():
            raise ModelRegistryError(f"Model registry not found: {path}")
        raw = yaml.safe_load(path.read_text()) or {}
        specs = {key: ModelSpec(key=key, **entry) for key, entry in (raw.get("models") or {}).items()}
        return cls(specs, root=path.parent.parent)

    def get(self, key: str) -> ModelSpec:
        try:
            return self.specs[key]
        except KeyError as exc:
            raise ModelRegistryError(f"Model '{key}' is not in the registry") from exc

    def path_for(self, spec: ModelSpec) -> Path:
        return (self.root / spec.file).resolve()

    def resolve(self, key: str, production: bool) -> tuple[ModelSpec, Path]:
        """Return the spec and verified path for a model, enforcing checksum and licence rules."""
        spec = self.get(key)
        path = self.path_for(spec)
        if not path.is_file():
            raise ModelRegistryError(f"Model file missing for '{key}': {path}. Run: liveness models fetch")
        if production and not spec.commercial_use:
            raise ModelRegistryError(f"Model '{key}' ({spec.license}) is not cleared for commercial use")
        stat = path.stat()
        actual = _cached_sha(str(path), stat.st_mtime_ns, stat.st_size)
        if spec.sha256 is None:
            if production:
                raise ModelRegistryError(f"Model '{key}' has no pinned sha256; run: liveness models pin")
            logger.warning("model_registry.unpinned", extra={"model": key, "sha256": actual})
        elif actual != spec.sha256:
            raise ModelRegistryError(f"Checksum mismatch for '{key}': expected {spec.sha256}, got {actual}")
        return spec, path

    def versions(self) -> Dict[str, str]:
        return {key: spec.version for key, spec in self.specs.items()}
