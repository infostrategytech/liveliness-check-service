"""POST /v1/face-match: Backend only, synchronous, signed. Contract: spec v1.1 sections 6.3 and 6.4."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from redis.exceptions import RedisError
from starlette.concurrency import run_in_threadpool

from liveness_service.api.dependencies import component, require_service_key
from liveness_service.schemas.face_match import FaceMatchRequest, FaceMatchResponse
from liveness_service.security.idempotency import IdempotencyConflict, IdempotencyInProgress
from liveness_service.services.face_match import InvalidIdPhoto, ModelThresholdConflict, ShadowNotAllowed

router = APIRouter(prefix="/v1", tags=["face match"], dependencies=[Depends(require_service_key)])


@router.post("/face-match", response_model=FaceMatchResponse)
async def face_match(
    req: FaceMatchRequest,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    service=Depends(component("face_match_service")),
) -> dict:
    try:
        outcome = await run_in_threadpool(service.handle, req, idempotency_key)
    except IdempotencyConflict as exc:
        raise HTTPException(409, "Idempotency-Key reused with a different request") from exc
    except IdempotencyInProgress as exc:
        raise HTTPException(409, "Comparison in progress; retry the same Idempotency-Key",
                            headers={"Retry-After": "1"}) from exc
    except RedisError as exc:
        raise HTTPException(503, "Face-match idempotency storage unavailable") from exc
    except ModelThresholdConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except InvalidIdPhoto as exc:
        raise HTTPException(422, str(exc)) from exc
    except ShadowNotAllowed as exc:
        raise HTTPException(403, str(exc)) from exc
    return outcome.response
