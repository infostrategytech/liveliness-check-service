"""Operational endpoints: Prometheus metrics, result-signing keys and the model inventory."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Response

from liveness_service.api.dependencies import get_container
from liveness_service.monitoring.metrics import metrics_payload

router = APIRouter(tags=["ops"])


@router.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    body, content_type = metrics_payload()
    return Response(body, media_type=content_type)


@router.get("/.well-known/jwks.json")
def jwks(container=Depends(get_container)) -> dict:
    return container.signer.jwks()


@router.get("/v1/models")
def model_inventory(container=Depends(get_container)) -> dict:
    reg = container.registry
    return {
        "environment": container.settings.ENVIRONMENT,
        "active_face_match": container.face_match_inventory(),
        "models": {k: {"version": s.version, "task": s.task, "license": s.license,
                       "commercial_use": s.commercial_use, "pinned": s.sha256 is not None,
                       "present": reg.path_for(s).is_file()} for k, s in reg.specs.items()},
    }
