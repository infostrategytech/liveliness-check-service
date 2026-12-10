"""Development playground: face match against an uploaded ID photo, and server-side liveness guidance.

It builds the same FaceMatchRequest the Backend sends and runs it through FaceMatchService, so what you see
here is what the Backend would get, signature included. Disabled unless ENABLE_DEMO_ENDPOINTS=true, and never
served in production.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from liveness_service.api.dependencies import component, get_container
from liveness_service.api.uploads import read_image
from liveness_service.core.image import decode_camera_frame
from liveness_service.pipelines.liveness.catalog import CHALLENGE_CATALOG, HEAD_TURN_CHALLENGES
from liveness_service.pipelines.liveness.movement import MovementUnavailable, measure_challenge_movement
from liveness_service.pipelines.liveness.state_machine import DEFAULT_VERIFIER
from liveness_service.schemas.face_match import FaceMatchRequest, IdDocument
from liveness_service.services.face_match import InvalidIdPhoto


def require_demo_enabled(container=Depends(get_container)) -> None:
    s = container.settings
    if not s.ENABLE_DEMO_ENDPOINTS or s.is_production:
        raise HTTPException(404, "Not found")


router = APIRouter(prefix="/api/demo", tags=["demo"], dependencies=[Depends(require_demo_enabled)])


def _signature_matches(signer, response: dict) -> bool:
    try:
        return signer.verify(response["signature"]) == {k: v for k, v in response.items() if k != "signature"}
    except Exception:
        return False


@router.post("/face-match")
async def demo_face_match(
    id_photo: UploadFile = File(..., description="Mock BVN/NIN photo, as the Backend would fetch it"),
    capture_ref: Optional[str] = Form(None, description="From a successful liveness check"),
    capture_sha256: Optional[str] = Form(None),
    selfie: Optional[UploadFile] = File(None, description="Use instead of capture_ref to test any photo"),
    threshold: float = Form(0.35, ge=-1, le=1),
    id_type: str = Form("BVN", pattern="^(BVN|NIN)$"),
    container=Depends(get_container),
    service=Depends(component("face_match_service")),
) -> dict:
    limit = container.settings.MAX_IMAGE_BYTES
    if selfie is not None and selfie.filename:
        data = await read_image(selfie, limit, "Selfie")
        capture_ref = container.capture_store.put("demo_" + uuid.uuid4().hex, data)
        capture_sha256 = hashlib.sha256(data).hexdigest()
    if not capture_ref or not capture_sha256:
        raise HTTPException(422, "Run a liveness check first or upload a selfie")

    id_bytes = await read_image(id_photo, container.settings.FACE_MATCH_MAX_ID_PHOTO_BYTES, "ID photo")
    req = FaceMatchRequest(
        request_id="demo_" + uuid.uuid4().hex[:12],
        kyc_session_id="demo_session",
        liveness_session_id="demo_liveness",
        capture_ref=capture_ref,
        capture_sha256=capture_sha256,
        id_document=IdDocument(type=id_type, photo_base64=base64.b64encode(id_bytes).decode(), provider="demo_upload",
                               fetched_at=datetime.now(timezone.utc)),
        threshold=threshold,
        threshold_version="demo",
    )
    try:
        outcome = await run_in_threadpool(service.handle, req)
    except InvalidIdPhoto as exc:
        raise HTTPException(422, str(exc)) from exc

    r = outcome.result
    return {
        "response": outcome.response,
        "signature_valid": _signature_matches(container.signer, outcome.response),
        "diagnostics": {
            "latency_ms": r.latency_ms if r else None,
            "detail": r.detail if r else None,
            "selfie_metrics": r.selfie_quality.metrics if r and r.selfie_quality else None,
            "id_photo_metrics": r.id_photo_quality.metrics if r and r.id_photo_quality else None,
            "inconclusive_margin": container.settings.FACE_MATCH_INCONCLUSIVE_MARGIN,
        },
    }


@router.post("/liveness/guidance")
async def demo_liveness_guidance(
    frame: UploadFile = File(..., description="One camera frame"),
    code: Optional[str] = Form(None, description="Challenge being performed, e.g. TURN_LEFT"),
    trace: str = Form("[]", description="Samples returned by earlier guidance calls for this challenge"),
    t_ms: float = Form(0, ge=0, le=60_000),
    include_points: bool = Form(False),
    container=Depends(get_container),
    assessor=Depends(component("frame_assessor")),
) -> dict:
    """Server-side live guidance: assess one frame, measure the movement and run the capture-trace state machine
    on the client's running trace. Advisory only: the final package is re-measured from its own frames."""
    data = await read_image(frame, container.settings.MAX_IMAGE_BYTES, "Frame")
    out = await run_in_threadpool(_assess_guidance, assessor, data, code, include_points)
    if code is None or out["movement"] is None:
        return out
    if code not in CHALLENGE_CATALOG:
        raise HTTPException(400, "Unknown challenge code")
    history = _guidance_history(trace, container.settings.LIVENESS_MAX_FRAMES_PER_STEP)
    return _evaluate_guidance_sample(out, code, t_ms, history)


@router.post("/liveness/turn-guidance")
async def demo_turn_guidance(
    frames: list[UploadFile] = File(..., min_length=1, max_length=8),
    timestamps: list[float] = Form(..., min_length=1, max_length=8),
    code: str = Form(...),
    trace: str = Form("[]"),
    container=Depends(get_container),
    assessor=Depends(component("frame_assessor")),
) -> dict:
    """Assess a short burst in camera capture order, independently of request timing."""
    if code not in HEAD_TURN_CHALLENGES:
        raise HTTPException(400, "Unknown head-turn challenge")
    settings = container.settings
    if (
        len(frames) != len(timestamps)
        or any(not math.isfinite(t) or not 0 <= t <= settings.LIVENESS_MAX_STEP_DURATION_MS for t in timestamps)
        or any(b <= a for a, b in zip(timestamps, timestamps[1:], strict=False))
    ):
        raise HTTPException(400, "Invalid head-turn frame timestamps")

    history = _guidance_history(trace, settings.LIVENESS_MAX_FRAMES_PER_STEP - len(frames))
    images = [await read_image(frame, settings.MAX_IMAGE_BYTES, "Frame") for frame in frames]
    if sum(map(len, images)) > settings.LIVENESS_MAX_EVIDENCE_BYTES:
        raise HTTPException(413, "Guidance frames exceed the upload limit")

    results = await run_in_threadpool(_evaluate_turn_burst, assessor, images, timestamps, code, history)
    return {"frames": results}


def _evaluate_turn_burst(assessor, images, timestamps, code, history):
    results = []
    for data, t_ms in zip(images, timestamps, strict=True):
        sample = _assess_guidance(assessor, data, code, include_points=False)
        sample.pop("face_assessment")
        if sample["movement"] is not None:
            _evaluate_guidance_sample(sample, code, t_ms, history)
            history.append({"t_ms": t_ms, **sample["movement"]})
        results.append(sample)
    return results


def _assess_guidance(assessor, data, code, include_points):
    try:
        image = decode_camera_frame(data)
    except (ValueError, OSError, UnidentifiedImageError) as exc:
        raise HTTPException(400, "Invalid image") from exc
    assessment = assessor.analyze(image, head_turn=code in HEAD_TURN_CHALLENGES)
    try:
        movement = measure_challenge_movement(assessment, code) if assessment["status"] == "OK" else None
    except MovementUnavailable:
        movement = None
    if assessment.get("landmarks") and not include_points:
        assessment["landmarks"] = {k: v for k, v in assessment["landmarks"].items() if k != "points"}
    out = {"status": "GUIDANCE_ONLY", "face_assessment": assessment, "movement": movement,
           "user_message": assessment.get("instruction")}
    if code is None:
        return out
    if movement is None:
        out["reason_code"] = (assessment.get("reason_code") if assessment["status"] != "OK" else "MOVEMENT_UNAVAILABLE")
        if assessment["status"] == "OK":
            out["user_message"] = "Keep your face visible; movement measurement unavailable. Try again."
        return out
    return out


def _guidance_history(trace, max_samples):
    try:
        history = json.loads(trace)
    except ValueError as exc:
        raise HTTPException(400, "trace must be a JSON list") from exc
    if not isinstance(history, list) or len(history) > max_samples:
        raise HTTPException(400, "Invalid guidance trace")
    return history


def _evaluate_guidance_sample(out, code, t_ms, history):
    ok, reason, details = DEFAULT_VERIFIER.evaluate(code, [*history, {"t_ms": t_ms, **out["movement"]}])
    out.update(movement_complete=ok, reason_code=reason, challenge_diagnostics=details,
               user_message=DEFAULT_VERIFIER.instruction(code, reason, details))
    return out
