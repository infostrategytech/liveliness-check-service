"""Central liveness endpoint (spec v1.1 section 7): every liveness call from mobile and web comes through here.

POST /v1/liveness/captures, multipart: metadata (JSON), neutral_frame, optional step_frames.
  challenge_id null  -> passive check; STEP_UP_REQUIRED returns the challenge session to answer
  challenge_id set   -> answer to that challenge: challenge_nonce, challenge_evidence.groups (frame timestamps
                        per challenge) and step_frames (every frame of every group, in order), same neutral_frame
Registered mode requires a Backend-issued bearer token and an Idempotency-Key matching package_id.
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from pydantic import ValidationError
from redis.exceptions import RedisError
from starlette.concurrency import run_in_threadpool

from liveness_service.api.dependencies import component, get_container
from liveness_service.api.uploads import read_image
from liveness_service.schemas.captures import CaptureMetadata
from liveness_service.security.auth import AuthError
from liveness_service.services.liveness import CaptureRejected

router = APIRouter(prefix="/v1/liveness", tags=["liveness"])


@router.post("/captures")
async def process_capture(
    metadata: str = Form(...),
    neutral_frame: UploadFile = File(...),
    step_frames: Optional[list[UploadFile]] = File(None),
    authorization: str | None = Header(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    container=Depends(get_container),
) -> dict:
    settings = container.settings
    if not settings.ENABLE_REGISTERED_LIVENESS and (
        not settings.ENABLE_LOCAL_CAPTURE_API or settings.is_production
    ):
        raise HTTPException(503, "Local capture API disabled")
    claims = None
    if settings.ENABLE_REGISTERED_LIVENESS:
        try:
            claims = await run_in_threadpool(container.session_token_verifier.verify, authorization)
        except AuthError as exc:
            raise HTTPException(exc.status_code, exc.detail) from exc
    if len(metadata) > 65536:
        raise HTTPException(413, "Metadata too large")
    try:
        meta = CaptureMetadata.model_validate_json(metadata)
    except ValidationError as exc:
        raise HTTPException(422, "Invalid capture metadata") from exc
    try:
        if len(step_frames or []) > settings.LIVENESS_MAX_CHALLENGE_FRAMES:
            raise HTTPException(413, "Too many challenge frames")
        neutral = await read_image(neutral_frame, settings.MAX_IMAGE_BYTES, "Neutral frame")
        steps, total = [], len(neutral)
        for f in step_frames or []:
            data = await read_image(f, settings.MAX_IMAGE_BYTES, "Step frame")
            total += len(data)
            if total > settings.LIVENESS_MAX_EVIDENCE_BYTES:
                raise HTTPException(413, "Challenge evidence exceeds the upload limit")
            steps.append(data)
    finally:
        await neutral_frame.close()
        for f in step_frames or []:
            await f.close()
    try:
        service = await run_in_threadpool(component("liveness_service"), container)
        if claims is not None:
            return await run_in_threadpool(
                container.registered_liveness.upload, service, claims, idempotency_key, meta, neutral, steps,
            )
        return await run_in_threadpool(service.process, meta, neutral, steps)
    except CaptureRejected as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
    except RedisError as exc:
        raise HTTPException(503, "Liveness session storage is unavailable") from exc


@router.get("/challenges")
def list_challenges() -> dict:
    """Catalogue of challenge types, for client-side instructions and icons."""
    from liveness_service.pipelines.liveness.catalog import CHALLENGE_CATALOG

    return {"challenges": list(CHALLENGE_CATALOG.values())}
