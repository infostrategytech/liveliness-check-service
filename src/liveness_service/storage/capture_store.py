"""Encrypted storage for verified live captures, addressed by capture_ref.

LocalCaptureStore writes Fernet-encrypted files on disk and is meant for development and single-node setups.
Production uses the shared bucket agreed with Backend; implement ObjectStoreCaptureStore with the same
interface (put/get) and switch it in the factory.
"""
from __future__ import annotations

import hashlib
import re
import tempfile
from os import replace
from pathlib import Path
from typing import Optional, Protocol

from cryptography.fernet import Fernet, InvalidToken

_REF_PREFIX = "local://"
_SAFE_KEY = re.compile(r"^[A-Za-z0-9_\-]{6,128}$")


class CaptureNotFound(Exception):
    pass


class CaptureIntegrityError(Exception):
    pass


class CaptureStore(Protocol):
    def put(self, key: str, data: bytes) -> str: ...
    def get(self, capture_ref: str, expected_sha256: Optional[str] = None) -> bytes: ...
    def delete(self, capture_ref: str) -> None: ...


class LocalCaptureStore:
    def __init__(self, root: Path, encryption_key: Optional[str]):
        self._root = root
        self._fernet = Fernet(encryption_key.encode()) if encryption_key else None
        root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        if not _SAFE_KEY.match(key):
            raise ValueError("Invalid capture key")
        return self._root / f"{key}.bin"

    def put(self, key: str, data: bytes) -> str:
        blob = self._fernet.encrypt(data) if self._fernet else data
        path = self._path(key)
        with tempfile.NamedTemporaryFile(dir=self._root, delete=False) as output:
            temporary_path = Path(output.name)
            try:
                output.write(blob)
                output.close()
                replace(temporary_path, path)
            finally:
                temporary_path.unlink(missing_ok=True)
        return _REF_PREFIX + key

    def delete(self, capture_ref: str) -> None:
        if not capture_ref.startswith(_REF_PREFIX):
            raise CaptureNotFound("Unsupported capture_ref scheme")
        self._path(capture_ref[len(_REF_PREFIX):]).unlink(missing_ok=True)

    def get(self, capture_ref: str, expected_sha256: Optional[str] = None) -> bytes:
        if not capture_ref.startswith(_REF_PREFIX):
            raise CaptureNotFound(f"Unsupported capture_ref scheme: {capture_ref.split(':', 1)[0]}")
        path = self._path(capture_ref[len(_REF_PREFIX):])
        if not path.is_file():
            raise CaptureNotFound(capture_ref)
        blob = path.read_bytes()
        try:
            data = self._fernet.decrypt(blob) if self._fernet else blob
        except InvalidToken as exc:
            raise CaptureIntegrityError("Capture could not be decrypted") from exc
        if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise CaptureIntegrityError("Capture sha256 does not match")
        return data
