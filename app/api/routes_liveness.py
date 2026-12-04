
from __future__ import annotations

import json
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.api.deps import get_challenge_manager, get_occlusion_service
from app.core.config import settings
from app.services.liveness_challenge import CHALLENGE_CATALOG


router = APIRouter(prefix="/api/liveness", tags=["liveness"])


@router.get("/challenges")
def list_challenges() -> dict:
    return {"challenges": list(CHALLENGE_CATALOG.values())}


@router.post("/session")
def create_liveness_session(num_challenges: int = settings.LIVENESS_NUM_CHALLENGES) -> dict:
    return get_challenge_manager().create_session(num_challenges=num_challenges)


@router.post("/verify")
async def verify_liveness_session(
    session_id: str = Form(...),
    nonce: str = Form(...),
    telemetry_json: str = Form(...),
    neutral_frame: UploadFile = File(...),
    step_frames: List[UploadFile] = File(...),
) -> dict:
    try:
        telemetry = json.loads(telemetry_json)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid telemetry_json: {exc}") from exc

    limit = settings.MAX_IMAGE_BYTES
    neutral_bytes = await neutral_frame.read(limit + 1)
    if not neutral_bytes or len(neutral_bytes) > limit:
        raise HTTPException(status_code=400, detail="Neutral frame is missing or exceeds limit")

    step_bytes: List[bytes] = []
    for frame in step_frames:
        data = await frame.read(limit + 1)
        if not data or len(data) > limit:
            raise HTTPException(status_code=400, detail="Step frame is missing or exceeds limit")
        step_bytes.append(data)

    return get_challenge_manager().verify_submission(
        session_id=session_id,
        nonce=nonce,
        neutral_bytes=neutral_bytes,
        step_frames_bytes=step_bytes,
        telemetry=telemetry,
        occlusion_service=get_occlusion_service(),
    )
