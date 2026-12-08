"""Single-frame diagnostics used by the web demo: quality, occlusion and passive PAD."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from liveness_service.api.dependencies import component, get_container
from liveness_service.api.uploads import parse_face_box, read_image
from liveness_service.pipelines.liveness.catalog import GENERIC_SECURITY_MESSAGE

router = APIRouter(prefix="/api", tags=["diagnostics"])


@router.post("/analyze")
async def analyze_frame(
    image: UploadFile = File(...),
    face_x: Optional[float] = Form(None), face_y: Optional[float] = Form(None),
    face_width: Optional[float] = Form(None), face_height: Optional[float] = Form(None),
    occlusion_gate=Depends(component("occlusion_gate")),
    container=Depends(get_container),
) -> dict:
    """Image quality, occlusion and (if installed) passive PAD for one frame."""
    data = await read_image(image, container.settings.MAX_IMAGE_BYTES)
    box = parse_face_box(face_x, face_y, face_width, face_height)
    try:
        result = await run_in_threadpool(occlusion_gate.analyze_frame, data, box)
        try:
            pad = await run_in_threadpool(container.pad_model.evaluate_frame, data, box)
        except Exception:
            pad = None
        result["passive_pad"] = pad
        if result["status"] == "OK" and pad and pad["band"] == "SUSPECTED_SPOOF":
            result.update(status="SPOOF", reason_code="PASSIVE_PAD_SPOOF", instruction=GENERIC_SECURITY_MESSAGE)
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, f"Could not analyze image: {exc}") from exc


@router.post("/pad-frame")
async def pad_single_frame(
    image: UploadFile = File(...),
    face_x: Optional[float] = Form(None), face_y: Optional[float] = Form(None),
    face_width: Optional[float] = Form(None), face_height: Optional[float] = Form(None),
    pad_model=Depends(component("pad_model")),
    container=Depends(get_container),
) -> dict:
    data = await read_image(image, container.settings.MAX_IMAGE_BYTES)
    box = parse_face_box(face_x, face_y, face_width, face_height)
    try:
        return await run_in_threadpool(pad_model.evaluate_frame, data, box)
    except Exception as exc:
        raise HTTPException(400, f"Could not evaluate frame: {exc}") from exc
