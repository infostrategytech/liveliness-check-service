"""Store verified captures encrypted at rest in local files or S3."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
import time
from os import replace
from pathlib import Path
from typing import Optional, Protocol, Sequence, Union

from cryptography.fernet import Fernet, InvalidToken, MultiFernet

_REF_PREFIX = "local://"
_SAFE_KEY = re.compile(r"^[A-Za-z0-9_\-]{6,128}$")


class CaptureNotFound(Exception):
    pass


class CaptureIntegrityError(Exception):
    pass


class CaptureStore(Protocol):
    def put(self, key: str, data: bytes) -> str: ...
    def get(self, capture_ref: str, expected_sha256: Optional[str] = None) -> bytes: ...
    def stored_at(self, capture_ref: str) -> float: ...
    def delete(self, capture_ref: str) -> None: ...


def parse_keys(raw: Union[None, str, Sequence[str]]) -> list[str]:
    if not raw:
        return []
    items = raw.split(",") if isinstance(raw, str) else raw
    return [k.strip() for k in items if k and k.strip()]


class LocalCaptureStore:
    def __init__(self, root: Path, encryption_key: Union[None, str, Sequence[str]]):
        self._root = root
        keys = parse_keys(encryption_key)
        self._fernet = MultiFernet([Fernet(k.encode()) for k in keys]) if keys else None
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
                os.replace(temporary_path, path)
            finally:
                temporary_path.unlink(missing_ok=True)
        return _REF_PREFIX + key

    def _ref_path(self, capture_ref: str) -> Path:
        if not capture_ref.startswith(_REF_PREFIX):
            raise CaptureNotFound(f"Unsupported capture_ref scheme: {capture_ref.split(':', 1)[0]}")
        try:
            path = self._path(capture_ref[len(_REF_PREFIX):])
        except ValueError as exc:
            raise CaptureNotFound(capture_ref) from exc
        if not path.is_file():
            raise CaptureNotFound(capture_ref)
        return path

    def delete(self, capture_ref: str) -> None:
        try:
            self._ref_path(capture_ref).unlink(missing_ok=True)
        except CaptureNotFound:
            pass

    def stored_at(self, capture_ref: str) -> float:
        """Unix timestamp when the capture was stored."""
        return self._ref_path(capture_ref).stat().st_mtime

    def get(self, capture_ref: str, expected_sha256: Optional[str] = None) -> bytes:
        path = self._ref_path(capture_ref)
        blob = path.read_bytes()
        try:
            data = self._fernet.decrypt(blob) if self._fernet else blob
        except InvalidToken as exc:
            raise CaptureIntegrityError("Capture could not be decrypted") from exc
        if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise CaptureIntegrityError("Capture sha256 does not match")
        return data

    def rotate_keys(self) -> int:
        """Re-encrypt captures with the primary key and return the number updated."""
        if self._fernet is None:
            return 0
        done = 0
        for path in self._root.glob("*.bin"):
            st = path.stat()
            path.write_bytes(self._fernet.rotate(path.read_bytes()))
            os.utime(path, (st.st_atime, st.st_mtime))  # the retention clock keeps the original store time
            done += 1
        return done

    def purge(self, retention_sec: float) -> int:
        """Delete captures past the retention period and return the number removed."""
        cutoff = time.time() - retention_sec
        done = 0
        for path in self._root.glob("*.bin"):
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
                done += 1
        return done


_S3_PREFIX = "s3://"
_STORED_AT = "stored-at"  # object metadata: original store time, kept through key rotation


class S3CaptureStore:
    def __init__(self, bucket: str, encryption_key: Union[None, str, Sequence[str]], prefix: str = "captures/",
                 kms_key_id: Optional[str] = None, client=None):
        self._bucket = bucket
        self._prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
        self._kms_key_id = kms_key_id
        keys = parse_keys(encryption_key)
        self._fernet = MultiFernet([Fernet(k.encode()) for k in keys]) if keys else None
        if client is None:
            import boto3

            client = boto3.client("s3")
        self._s3 = client

    def _object_key(self, key: str) -> str:
        if not _SAFE_KEY.match(key):
            raise ValueError("Invalid capture key")
        return f"{self._prefix}{key}.bin"

    def _ref_key(self, capture_ref: str) -> str:
        head = f"{_S3_PREFIX}{self._bucket}/"
        if not capture_ref.startswith(head):
            raise CaptureNotFound(f"Unsupported capture_ref: {capture_ref.split('/', 3)[:3]}")
        obj = capture_ref[len(head):]
        if not obj.startswith(self._prefix) or not obj.endswith(".bin") or not _SAFE_KEY.match(
                obj[len(self._prefix):-4]):
            raise CaptureNotFound(capture_ref)
        return obj

    def _put_object(self, obj: str, blob: bytes, stored_at: float) -> None:
        extra = {"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": self._kms_key_id} if self._kms_key_id else {}
        self._s3.put_object(Bucket=self._bucket, Key=obj, Body=blob, ContentType="application/octet-stream",
                            Metadata={_STORED_AT: f"{stored_at:.3f}"}, **extra)

    def put(self, key: str, data: bytes) -> str:
        obj = self._object_key(key)
        self._put_object(obj, self._fernet.encrypt(data) if self._fernet else data, time.time())
        return f"{_S3_PREFIX}{self._bucket}/{obj}"

    def _missing(self, exc: Exception) -> bool:
        code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
        return code in ("NoSuchKey", "404", "NotFound")

    def delete(self, capture_ref: str) -> None:
        self._s3.delete_object(Bucket=self._bucket, Key=self._ref_key(capture_ref))

    def stored_at(self, capture_ref: str) -> float:
        obj = self._ref_key(capture_ref)
        try:
            head = self._s3.head_object(Bucket=self._bucket, Key=obj)
        except Exception as exc:
            if self._missing(exc):
                raise CaptureNotFound(capture_ref) from exc
            raise
        meta = head.get("Metadata", {}).get(_STORED_AT)
        return float(meta) if meta else head["LastModified"].timestamp()

    def get(self, capture_ref: str, expected_sha256: Optional[str] = None) -> bytes:
        obj = self._ref_key(capture_ref)
        try:
            blob = self._s3.get_object(Bucket=self._bucket, Key=obj)["Body"].read()
        except Exception as exc:
            if self._missing(exc):
                raise CaptureNotFound(capture_ref) from exc
            raise
        try:
            data = self._fernet.decrypt(blob) if self._fernet else blob
        except InvalidToken as exc:
            raise CaptureIntegrityError("Capture could not be decrypted") from exc
        if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise CaptureIntegrityError("Capture sha256 does not match")
        return data

    def _objects(self):
        pages = self._s3.get_paginator("list_objects_v2").paginate(Bucket=self._bucket, Prefix=self._prefix)
        for page in pages:
            for item in page.get("Contents", []):
                if item["Key"].endswith(".bin"):
                    yield item["Key"]

    def rotate_keys(self) -> int:
        if self._fernet is None:
            return 0
        done = 0
        for obj in self._objects():
            ref = f"{_S3_PREFIX}{self._bucket}/{obj}"
            stored = self.stored_at(ref)
            blob = self._s3.get_object(Bucket=self._bucket, Key=obj)["Body"].read()
            self._put_object(obj, self._fernet.rotate(blob), stored)
            done += 1
        return done

    def purge(self, retention_sec: float) -> int:
        """Rely on the bucket lifecycle policy for expiration."""
        cutoff = time.time() - retention_sec
        done = 0
        for obj in list(self._objects()):
            if self.stored_at(f"{_S3_PREFIX}{self._bucket}/{obj}") < cutoff:
                self._s3.delete_object(Bucket=self._bucket, Key=obj)
                done += 1
        return done


def build_capture_store(settings):
    key = settings.CAPTURE_ENCRYPTION_KEY.get_secret_value() or None
    if key is None and settings.ENVIRONMENT not in {"dev", "development"}:
        raise RuntimeError("CAPTURE_ENCRYPTION_KEY is required outside development")
    if settings.CAPTURE_STORE_BACKEND == "s3":
        if not settings.CAPTURE_S3_BUCKET:
            raise RuntimeError("CAPTURE_S3_BUCKET is required when CAPTURE_STORE_BACKEND=s3")
        return S3CaptureStore(settings.CAPTURE_S3_BUCKET, key, settings.CAPTURE_S3_PREFIX,
                              settings.CAPTURE_S3_KMS_KEY_ID or None)
    return LocalCaptureStore(settings.CAPTURE_STORE_DIR, key)
