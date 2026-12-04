from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.api.deps import get_occlusion_service, get_pad_service
from app.core.config import settings
from app.schemas.liveness import FaceBox
from app.services.liveness_challenge import GENERIC_SECURITY_MESSAGE


router = APIRouter(prefix="/api", tags=["occlusion-and-pad"])


def _parse_optional_box(
    face_x: Optional[float],
    face_y: Optional[float],
    face_width: Optional[float],
    face_height: Optional[float],
) -> Optional[FaceBox]:
    vals = (face_x, face_y, face_width, face_height)
    if not any(v is not None for v in vals):
        return None
    if any(v is None for v in vals):
        raise HTTPException(status_code=400, detail="Provide all four face box values")
    if face_width <= 0 or face_height <= 0:
        raise HTTPException(status_code=400, detail="Face box dimensions must be positive")
    return FaceBox(x=face_x, y=face_y, width=face_width, height=face_height)


async def _read_image_bytes(image: UploadFile) -> bytes:
    limit = settings.MAX_IMAGE_BYTES
    data = await image.read(limit + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Image is empty")
    if len(data) > limit:
        raise HTTPException(status_code=413, detail="Image exceeds maximum upload limit")
    return data


@router.post("/analyze")
async def analyze_frame(
    image: UploadFile = File(...),
    face_x: Optional[float] = Form(None),
    face_y: Optional[float] = Form(None),
    face_width: Optional[float] = Form(None),
    face_height: Optional[float] = Form(None),
) -> dict:
    """Check image quality, occlusion, and passive PAD for one frame."""
    image_bytes = await _read_image_bytes(image)
    face_box = _parse_optional_box(face_x, face_y, face_width, face_height)

    try:
        result = get_occlusion_service().analyze_frame(image_bytes, face_box=face_box)
        pad_service = get_pad_service()
        pad_result = pad_service.evaluate_frame(image_bytes, face_box=face_box) if pad_service else None
        result["passive_pad"] = pad_result
        if result["status"] == "OK" and pad_result and pad_result["band"] == "SUSPECTED_SPOOF":
            result["status"] = "SPOOF"
            result["reason_code"] = "PASSIVE_PAD_SPOOF"
            result["instruction"] = GENERIC_SECURITY_MESSAGE
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not analyze image: {exc}") from exc


@router.post("/pad-frame")
async def pad_single_frame(
    image: UploadFile = File(...),
    face_x: Optional[float] = Form(None),
    face_y: Optional[float] = Form(None),
    face_width: Optional[float] = Form(None),
    face_height: Optional[float] = Form(None),
) -> dict:
    """Evaluate one frame for passive PAD."""
    pad_service = get_pad_service()
    if pad_service is None:
        raise HTTPException(status_code=503, detail="Passive PAD models not installed")
    image_bytes = await _read_image_bytes(image)
    face_box = _parse_optional_box(face_x, face_y, face_width, face_height)
    try:
        return pad_service.evaluate_frame(image_bytes, face_box=face_box)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not evaluate frame: {exc}") from exc
