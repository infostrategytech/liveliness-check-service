
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.api.deps import get_occlusion_service
from app.core.config import settings
from app.schemas.liveness import FaceBox


router = APIRouter(prefix="/api", tags=["occlusion"])


@router.post("/analyze")
async def analyze_frame(
    image: UploadFile = File(...),
    face_x: Optional[float] = Form(None),
    face_y: Optional[float] = Form(None),
    face_width: Optional[float] = Form(None),
    face_height: Optional[float] = Form(None),
) -> dict:
    limit = settings.MAX_IMAGE_BYTES
    image_bytes = await image.read(limit + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Image is empty")
    if len(image_bytes) > limit:
        raise HTTPException(status_code=413, detail="Image exceeds maximum upload limit")

    box_values = (face_x, face_y, face_width, face_height)
    face_box = None
    if any(v is not None for v in box_values):
        if any(v is None for v in box_values):
            raise HTTPException(status_code=400, detail="Provide all four face box values")
        if face_width <= 0 or face_height <= 0:
            raise HTTPException(status_code=400, detail="Face box dimensions must be positive")
        face_box = FaceBox(x=face_x, y=face_y, width=face_width, height=face_height)

    try:
        return get_occlusion_service().analyze_frame(image_bytes, face_box=face_box)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not analyze image: {exc}") from exc
