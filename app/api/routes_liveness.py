from __future__ import annotations

import json
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.api.deps import get_challenge_manager, get_occlusion_service, get_pad_service
from app.core.config import settings
from app.schemas.liveness import FaceBox
from app.services.liveness_challenge import CHALLENGE_CATALOG, GENERIC_SECURITY_MESSAGE
from app.services.liveness_challenge.integrity import sha256_bytes


router = APIRouter(prefix="/api/liveness", tags=["liveness"])


@router.get("/challenges")
def list_challenges() -> dict:
    """List available liveness challenges."""
    return {"challenges": list(CHALLENGE_CATALOG.values())}


@router.post("/session")
def create_liveness_session(num_challenges: int = settings.LIVENESS_NUM_CHALLENGES) -> dict:
    """Create a session with randomized challenges and a one-time nonce."""
    return get_challenge_manager().create_session(num_challenges=num_challenges)


@router.post("/passive")
async def passive_liveness_check(
    image: UploadFile = File(...),
    face_x: Optional[float] = Form(None),
    face_y: Optional[float] = Form(None),
    face_width: Optional[float] = Form(None),
    face_height: Optional[float] = Form(None),
) -> dict:
    """Check image quality and occlusion before evaluating passive PAD."""
    pad_service = get_pad_service()
    if pad_service is None:
        raise HTTPException(status_code=503, detail="Passive PAD models missing. Run scripts/download_models.sh")

    limit = settings.MAX_IMAGE_BYTES
    image_bytes = await image.read(limit + 1)
    if not image_bytes or len(image_bytes) > limit:
        raise HTTPException(status_code=400, detail="Image is empty or exceeds size limit")

    box_vals = (face_x, face_y, face_width, face_height)
    face_box = None
    if any(v is not None for v in box_vals):
        if any(v is None for v in box_vals) or face_width <= 0 or face_height <= 0:
            raise HTTPException(status_code=400, detail="Provide valid positive face box dimensions")
        face_box = FaceBox(x=face_x, y=face_y, width=face_width, height=face_height)

    occ = get_occlusion_service().analyze_frame(image_bytes, face_box=face_box)
    if occ["status"] != "OK":
        return {
            "status": "RECAPTURE",
            "reason_code": occ["reason_code"],
            "user_message": occ["instruction"] or "Please adjust your position and try again.",
            "passive_pad": None,
            "step_up_session": None,
            "verified_selfie_sha256": None,
            "occlusion": occ,
            "model_version": pad_service.model_version,
        }

    pad = pad_service.evaluate_frame(image_bytes, face_box=face_box)
    band = pad["band"]
    if band == "GENUINE":
        return {
            "status": "SUCCESSFUL",
            "reason_code": "PASSIVE_LIVE_VERIFIED",
            "user_message": "Liveness check passed!",
            "passive_pad": pad,
            "step_up_session": None,
            "verified_selfie_sha256": sha256_bytes(image_bytes),
            "occlusion": occ,
            "model_version": pad["model_version"],
        }
    if band == "SUSPECTED_SPOOF":
        return {
            "status": "FAILED",
            "reason_code": "PASSIVE_PAD_SPOOF",
            "user_message": GENERIC_SECURITY_MESSAGE,
            "passive_pad": pad,
            "step_up_session": None,
            "verified_selfie_sha256": None,
            "occlusion": occ,
            "model_version": pad["model_version"],
        }

    step_up = get_challenge_manager().create_session(num_challenges=settings.LIVENESS_NUM_CHALLENGES)
    return {
        "status": "STEP_UP_REQUIRED",
        "reason_code": "PAD_INCONCLUSIVE",
        "user_message": "Quick extra verification needed. Please complete 3 short steps.",
        "passive_pad": pad,
        "step_up_session": step_up,
        "verified_selfie_sha256": None,
        "occlusion": occ,
        "model_version": pad["model_version"],
    }


@router.post("/verify")
async def verify_liveness_session(
    session_id: str = Form(...),
    nonce: str = Form(...),
    telemetry_json: str = Form(...),
    neutral_frame: UploadFile = File(...),
    step_frames: List[UploadFile] = File(...),
) -> dict:
    """Verify the submitted frames, challenge traces, and PAD results."""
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
        pad_service=get_pad_service(),
    )
