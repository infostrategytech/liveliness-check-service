"""Downloads models declared in the registry and verifies or pins their checksums."""
from __future__ import annotations

import io
import logging
import os
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from liveness_service.registry.model_registry import ModelRegistry, ModelSpec, sha256_file

logger = logging.getLogger(__name__)


@dataclass
class FetchResult:
    key: str
    status: str  # ok | unpinned | missing | mismatch | pinned
    sha256: Optional[str] = None


class ModelFetcher:
    """In-house models (source: null) come from $MODEL_STORE_URL/<key>/<version>/<file name>."""

    def __init__(self, registry: ModelRegistry, registry_path: Path, model_store_url: Optional[str] = None):
        self.registry = registry
        self.registry_path = registry_path
        self.model_store_url = model_store_url or os.environ.get("MODEL_STORE_URL")

    def _url_for(self, spec: ModelSpec) -> Optional[str]:
        if spec.source:
            return spec.source
        if self.model_store_url:
            return f"{self.model_store_url.rstrip('/')}/{spec.key}/{spec.version}/{Path(spec.file).name}"
        return None

    def download(self, spec: ModelSpec) -> Path:
        url = self._url_for(spec)
        if not url:
            raise RuntimeError(f"[{spec.key}] has no source and MODEL_STORE_URL is not set")
        logger.info("Downloading %s from %s", spec.key, url)
        with urllib.request.urlopen(url, timeout=300) as resp:  # noqa: S310 (URLs come from the reviewed registry)
            data = resp.read()
        if spec.archive_member:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                member = next((n for n in zf.namelist() if n.endswith(spec.archive_member)), None)
                if member is None:
                    raise RuntimeError(f"[{spec.key}] {spec.archive_member} not found in archive")
                data = zf.read(member)
        dest = self.registry.path_for(spec)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
        return dest

    def pin(self, key: str, digest: str) -> None:
        text = self.registry_path.read_text()
        pattern = re.compile(rf"(^  {re.escape(key)}:\n(?:    .*\n|\n)*?    sha256: )(\S+)", re.M)
        new, n = pattern.subn(lambda m: m.group(1) + digest, text, count=1)
        if n != 1:
            raise RuntimeError(f"[{key}] could not find the sha256 line to pin")
        self.registry_path.write_text(new)

    def run(self, keys: Optional[Iterable[str]] = None, download: bool = True, pin: bool = False,
            skip_unavailable: bool = False) -> list[FetchResult]:
        wanted = set(keys or self.registry.specs)
        results: list[FetchResult] = []
        for key, spec in self.registry.specs.items():
            if key not in wanted:
                continue
            path = self.registry.path_for(spec)
            if not path.is_file():
                if not download or (skip_unavailable and not self._url_for(spec)):
                    results.append(FetchResult(key, "missing"))
                    continue
                self.download(spec)
            digest = sha256_file(path)
            if pin:
                self.pin(key, digest)
                results.append(FetchResult(key, "pinned", digest))
            elif spec.sha256 and spec.sha256 != digest:
                results.append(FetchResult(key, "mismatch", digest))
            else:
                results.append(FetchResult(key, "ok" if spec.sha256 else "unpinned", digest))
        return results
