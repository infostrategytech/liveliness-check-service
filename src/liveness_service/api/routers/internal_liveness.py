"""Backend-only session registration and retained capture retrieval."""
from __future__ import annotations

import hashlib
import logging
from io import BytesIO

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError
from redis.exceptions import RedisError

from liveness_service.api.dependencies import get_container
from liveness_service.schemas.sessions import SessionRegistration
from liveness_service.security.auth import AuthError, ServiceKeyAuthenticator
from liveness_service.services.liveness import CaptureRejected
from liveness_service.storage.capture_store import CaptureIntegrityError, CaptureNotFound

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/internal/liveness", tags=["internal liveness"])


def require_registered_backend(
    container=Depends(get_container), x_service_key: str | None = Header(default=None),
) -> None:
    if not container.settings.ENABLE_REGISTERED_LIVENESS:
        raise HTTPException(404, "Not found")
    try:
        ServiceKeyAuthenticator(container.settings.service_api_keys).verify(x_service_key)
    except AuthError as exc:
        logger.warning("liveness.internal.authorization_denied status=%s", exc.status_code)
        raise HTTPException(exc.status_code, exc.detail) from exc


@router.post("/sessions", dependencies=[Depends(require_registered_backend)])
def register_session(request: SessionRegistration, container=Depends(get_container)) -> dict:
    try:
        return container.registered_liveness.register(request)
    except CaptureRejected as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
    except RedisError as exc:
        raise HTTPException(503, "Liveness session storage is unavailable") from exc


@router.get("/captures/image", dependencies=[Depends(require_registered_backend)])
def capture_image(
    capture_ref: str = Query(min_length=1, max_length=512),
    reviewer_id: str | None = Header(default=None, max_length=128, alias="X-Reviewer-Id"),
    container=Depends(get_container),
) -> Response:
    ref_hash = hashlib.sha256(capture_ref.encode()).hexdigest()
    outcome = "unavailable"
    session_id = None
    try:
        data, metadata = container.registered_liveness.read_capture(container.capture_store, capture_ref)
        session_id = metadata["liveness_session_id"]
        with Image.open(BytesIO(data)) as image:
            media_type = image.get_format_mimetype()
        if media_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise CaptureIntegrityError("Unsupported capture content type")
        outcome = "served"
        return Response(data, media_type=media_type, headers={
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        })
    except CaptureNotFound as exc:
        outcome = "not_found"
        raise HTTPException(404, "Capture is unavailable") from exc
    except (CaptureIntegrityError, UnidentifiedImageError, ValueError) as exc:
        outcome = "integrity_error"
        raise HTTPException(500, "Capture could not be read") from exc
    except (RedisError, OSError) as exc:
        raise HTTPException(503, "Capture storage is unavailable") from exc
    finally:
        logger.info("liveness.cms_image outcome=%s capture=%s session=%r reviewer=%r",
                    outcome, ref_hash, session_id, reviewer_id)
