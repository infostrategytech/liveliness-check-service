"""Mobile and web liveness capture endpoint."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from liveness_service.api.dependencies import component, get_container
from liveness_service.api.uploads import read_image
from liveness_service.schemas.captures import CaptureMetadata
from liveness_service.services.liveness import CaptureRejected

router = APIRouter(prefix="/v1/liveness", tags=["liveness"])


@router.post("/captures")
async def process_capture(
    metadata: str = Form(...),
    neutral_frame: Optional[UploadFile] = File(None),
    step_frames: Optional[list[UploadFile]] = File(None),
    container=Depends(get_container),
    service=Depends(component("liveness_service")),
) -> dict:
    settings = container.settings
    if not settings.ENABLE_LOCAL_CAPTURE_API:
        raise HTTPException(503, "Local capture API disabled")
    if len(metadata) > 65536:
        raise HTTPException(413, "Metadata too large")
    try:
        meta = CaptureMetadata.model_validate_json(metadata)
    except ValidationError as exc:
        raise HTTPException(422, "Invalid capture metadata") from exc
    try:
        if len(step_frames or []) > settings.LIVENESS_MAX_CHALLENGE_FRAMES:
            raise HTTPException(413, "Too many challenge frames")
        neutral = await read_image(neutral_frame, settings.MAX_IMAGE_BYTES, "Neutral frame") if neutral_frame else None
        steps, total = [], len(neutral or b"")
        for f in step_frames or []:
            data = await read_image(f, settings.MAX_IMAGE_BYTES, "Step frame")
            total += len(data)
            if total > settings.LIVENESS_MAX_EVIDENCE_BYTES:
                raise HTTPException(413, "Challenge evidence exceeds the upload limit")
            steps.append(data)
    finally:
        if neutral_frame:
            await neutral_frame.close()
        for f in step_frames or []:
            await f.close()
    try:
        return await run_in_threadpool(service.process, meta, neutral, steps)
    except CaptureRejected as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc


@router.get("/challenges")
def list_challenges() -> dict:
    """List challenge types for client instructions."""
    from liveness_service.pipelines.liveness.catalog import CHALLENGE_CATALOG

    return {"challenges": list(CHALLENGE_CATALOG.values())}
