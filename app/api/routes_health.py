
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.api.deps import get_occlusion_service, get_pad_service
from app.core.config import settings
from app.services.liveness_challenge import CHALLENGE_CATALOG


router = APIRouter(tags=["system"])


def _serve_file(path: Path, media_type: str) -> FileResponse:
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Asset not found: {path.name}")
    return FileResponse(path, media_type=media_type)


@router.get("/api/health")
def health() -> dict:
    svc = get_occlusion_service()
    pad = get_pad_service()
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "model": settings.OCCLUSION_FP32_MODEL_PATH.name,
        "model_version": svc.model_version,
        "unified_threshold": svc.threshold,
        "passive_pad_ready": pad is not None,
        "pad_model_version": pad.model_version if pad else None,
        "liveness_challenges_available": len(CHALLENGE_CATALOG),
        "local_landmarker_ready": settings.FACE_LANDMARKER_MODEL_PATH.is_file(),
    }


@router.get("/config.json")
def client_config() -> dict:
    return {
        "confidence": settings.MIN_FACE_DETECTION_CONFIDENCE,
        "presence_confidence": settings.MIN_FACE_PRESENCE_CONFIDENCE,
        "tracking_confidence": settings.MIN_FACE_TRACKING_CONFIDENCE,
        "fps": settings.TARGET_INFERENCE_FPS,
    }


@router.get("/models/face_landmarker.task")
def face_landmarker_asset() -> FileResponse:
    return _serve_file(settings.FACE_LANDMARKER_MODEL_PATH, "application/octet-stream")


@router.get("/models/face_detector.tflite")
def face_detector_asset() -> FileResponse:
    return _serve_file(settings.FACE_DETECTOR_MODEL_PATH, "application/octet-stream")


@router.get("/models/occlusion_fp32.onnx")
def occlusion_fp32_asset() -> FileResponse:
    return _serve_file(settings.OCCLUSION_FP32_MODEL_PATH, "application/octet-stream")


@router.get("/models/occlusion_int8.onnx")
def occlusion_int8_asset() -> FileResponse:
    return _serve_file(settings.OCCLUSION_INT8_MODEL_PATH, "application/octet-stream")


@router.get("/models/thresholds.json")
def thresholds_asset() -> FileResponse:
    return _serve_file(settings.OCCLUSION_THRESHOLDS_PATH, "application/json")
