"""Health, readiness, client config and model assets for the web demo."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from liveness_service.api.dependencies import get_container
from liveness_service.pipelines.liveness.catalog import CHALLENGE_CATALOG
from liveness_service.registry.model_registry import ModelRegistryError

router = APIRouter(tags=["system"])

# Assets downloaded by the browser demo are resolved through the model registry.
_BROWSER_ASSETS = {
    "face_landmarker.task": "face_landmarker",
    "face_detector.tflite": "face_detector",
    "occlusion_fp32.onnx": "occlusion_classifier",
    "occlusion_int8.onnx": "occlusion_classifier_int8",
}


@router.get("/api/health")
def health(container=Depends(get_container)) -> dict:
    """Liveness probe: always 200 while the process runs. Component states are reported, not enforced."""
    components = container.readiness()
    occ = components.get("occlusion_gate", {})
    pad = components.get("pad_model", {})
    try:
        landmarker_spec = container.registry.specs.get("face_landmarker")
    except ModelRegistryError:  # already reported per component by readiness()
        landmarker_spec = None
    return {
        "status": "ok" if all(c["ready"] for c in components.values()) else "degraded",
        "app": container.settings.APP_NAME,
        "environment": container.settings.ENVIRONMENT,
        "components": components,
        "infrastructure": container.infrastructure(),
        "model_version": occ.get("model_version"),
        "unified_threshold": container.occlusion_gate.threshold if occ.get("ready") else None,
        "passive_pad_ready": bool(pad.get("ready")),
        "pad_model_version": pad.get("model_version"),
        "liveness_challenges_available": len(CHALLENGE_CATALOG),
        "local_landmarker_ready": bool(landmarker_spec and container.registry.path_for(landmarker_spec).is_file()),
    }


@router.get("/api/ready")
def ready(container=Depends(get_container)) -> dict:
    """Readiness probe: 503 until every model-backed component can serve."""
    components = container.readiness()
    infrastructure = container.infrastructure()
    if not all(c["ready"] for c in (*components.values(), *infrastructure.values())):
        raise HTTPException(503, detail={**components, **infrastructure})
    return {"status": "ready", "components": components, "infrastructure": infrastructure}


@router.get("/config.json")
def client_config(container=Depends(get_container)) -> dict:
    s = container.settings
    return {"confidence": s.MIN_FACE_DETECTION_CONFIDENCE, "presence_confidence": s.MIN_FACE_PRESENCE_CONFIDENCE,
            "tracking_confidence": s.MIN_FACE_TRACKING_CONFIDENCE, "fps": s.TARGET_INFERENCE_FPS,
            "positioning": asdict(s.positioning), "quality": asdict(s.quality)}


def _serve(path: Path, media_type: str) -> FileResponse:
    if not path.is_file():
        raise HTTPException(404, f"Asset not found: {path.name}")
    return FileResponse(path, media_type=media_type)


@router.get("/models/thresholds.json")
def thresholds_asset(container=Depends(get_container)) -> FileResponse:
    spec = container.registry.specs.get("occlusion_classifier")
    rel = spec.params.get("thresholds_file") if spec else None
    return _serve(container.registry.root / rel if rel else Path("missing"), "application/json")


@router.get("/models/{filename}")
def model_asset(filename: str, container=Depends(get_container)) -> FileResponse:
    key = _BROWSER_ASSETS.get(filename)
    spec = container.registry.specs.get(key) if key else None
    if spec is None:
        raise HTTPException(404, "Unknown model asset")
    return _serve(container.registry.path_for(spec), "application/octet-stream")
