"""Backend endpoint for signed final liveness session results."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from liveness_service.api.dependencies import get_container, require_service_key

router = APIRouter(prefix="/v1/liveness", tags=["liveness"], dependencies=[Depends(require_service_key)])


@router.get("/sessions/{session_id}/result")
def session_result(session_id: str, container=Depends(get_container)) -> dict:
    result = container.session_results.result(session_id)
    if result is None:
        raise HTTPException(404, "Unknown or purged session")
    return result
