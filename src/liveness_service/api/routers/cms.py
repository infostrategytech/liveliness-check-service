"""Serve retained liveness captures to authorized CMS clients."""
from __future__ import annotations

import logging
import time
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import Response

from liveness_service.api.dependencies import get_container
from liveness_service.security.auth import AuthError
from liveness_service.storage.capture_store import CaptureIntegrityError, CaptureNotFound

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/cms", tags=["cms"])


def _media_type(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "application/octet-stream"


@router.get("/captures")
def get_capture(
    request: Request,
    capture_ref: str = Query(..., min_length=1, max_length=512),
    capture_sha256: Optional[str] = Query(None, pattern=r"^[a-f0-9]{64}$"),
    kyc_session_id: Optional[str] = Query(None, max_length=128),
    x_cms_key: Optional[str] = Header(default=None),
    x_actor_id: Optional[str] = Header(default=None, max_length=128),
    x_access_reason: Optional[str] = Header(default=None, max_length=256),
    container=Depends(get_container),
) -> Response:
    audit = {"task": "capture_access", "capture_ref": capture_ref, "kyc_session_id": kyc_session_id,
             "actor_id": x_actor_id, "reason": x_access_reason,
             "client": request.client.host if request.client else None}

    def refuse(code: int, detail: str, outcome: str):
        container.capture_audit.log({**audit, "outcome": outcome})
        logger.warning("capture_access.refused", extra={**audit, "outcome": outcome})
        raise HTTPException(code, detail)

    try:
        container.cms_authenticator.verify(x_cms_key)
    except AuthError as exc:
        refuse(exc.status_code, exc.detail, "unauthorized")
    if not x_actor_id or not x_access_reason:
        refuse(400, "X-Actor-Id and X-Access-Reason are required", "missing_actor_or_reason")

    store = container.capture_store
    retention = container.settings.CAPTURE_RETENTION_DAYS * 86400
    try:
        if time.time() - store.stored_at(capture_ref) > retention:
            refuse(410, "Capture is past its retention period", "expired")
        data = store.get(capture_ref, expected_sha256=capture_sha256)
    except CaptureNotFound:
        refuse(404, "Capture not found", "not_found")
    except CaptureIntegrityError:
        refuse(409, "Capture failed its integrity check", "integrity_failed")

    container.capture_audit.log({**audit, "outcome": "served", "bytes": len(data)})
    logger.info("capture_access.served", extra={**audit})
    return Response(data, media_type=_media_type(data),
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
