"""Face match use case: load the stored capture, compare with the ID photo, record, sign, cache.

Used by POST /v1/face-match (Backend) and by the development demo, so both run the identical path.
"""
from __future__ import annotations

import base64
import binascii
import logging
from dataclasses import dataclass
from typing import Optional

from liveness_service.monitoring.recorder import DecisionRecorder
from liveness_service.pipelines.face_match.pipeline import FaceMatchPipeline
from liveness_service.pipelines.face_match.types import FaceMatchResult, ImageQuality, MatchReason
from liveness_service.schemas.face_match import FaceMatchRequest
from liveness_service.security.idempotency import IdempotencyStore, fingerprint
from liveness_service.security.signing import ResultSigner
from liveness_service.storage.capture_store import CaptureIntegrityError, CaptureNotFound, CaptureStore

logger = logging.getLogger(__name__)


class InvalidIdPhoto(ValueError):
    """The ID photo field is too large or not valid base64."""


@dataclass
class FaceMatchOutcome:
    response: dict                        # the signed contract payload
    result: Optional[FaceMatchResult]     # full pipeline result (None when served from the idempotency cache)
    cached: bool = False


def quality_out(q: Optional[ImageQuality]) -> Optional[dict]:
    if q is None:
        return None
    out: dict = {"ok": q.ok}
    if q.issue:
        out["sub_reason"] = q.issue.value
    if q.notes:
        out["note"] = ",".join(q.notes)
    return out


class FaceMatchService:
    def __init__(self, pipeline: FaceMatchPipeline, store: CaptureStore, signer: ResultSigner,
                 idempotency: IdempotencyStore, recorder: DecisionRecorder, max_id_photo_bytes: int):
        self.pipeline = pipeline
        self.store = store
        self.signer = signer
        self.idempotency = idempotency
        self.recorder = recorder
        self.max_id_photo_bytes = max_id_photo_bytes

    def _decode_id_photo(self, b64: Optional[str]) -> Optional[bytes]:
        if not b64:
            return None
        if len(b64) > self.max_id_photo_bytes * 4 // 3 + 4:
            raise InvalidIdPhoto("ID photo exceeds size limit")
        try:
            return base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InvalidIdPhoto("id_document.photo_base64 is not valid base64") from exc

    def _tech_error(self, threshold: float, detail: str) -> FaceMatchResult:
        return FaceMatchResult(status="ERROR", reason_code=MatchReason.COMPARISON_TECH_ERROR, similarity_score=None,
                               threshold_applied=threshold, selfie_quality=None, id_photo_quality=None,
                               model_version=self.pipeline.model_version, detail=detail)

    def handle(self, req: FaceMatchRequest, idempotency_key: Optional[str] = None) -> FaceMatchOutcome:
        """Raises IdempotencyConflict or InvalidIdPhoto; every other failure becomes a typed result."""
        key = idempotency_key or req.request_id
        fp = fingerprint(req.model_dump(mode="json"))
        cached = self.idempotency.get(key, fp)
        if cached is not None:
            return FaceMatchOutcome(cached, None, cached=True)

        id_photo = self._decode_id_photo(req.id_document.photo_base64)
        try:
            selfie = self.store.get(req.capture_ref, expected_sha256=req.capture_sha256)
            result = self.pipeline.compare(selfie, id_photo, req.threshold)
        except CaptureNotFound:
            result = self._tech_error(req.threshold, "capture_not_found")
        except CaptureIntegrityError:
            logger.warning("face_match.capture_integrity_failed", extra={"kyc_session_id": req.kyc_session_id})
            result = self._tech_error(req.threshold, "capture_integrity_failed")

        self.recorder.face_match(result, {
            "request_id": req.request_id, "kyc_session_id": req.kyc_session_id, "id_type": req.id_document.type,
            "id_provider": req.id_document.provider, "threshold_version": req.threshold_version,
            "detail": result.detail,
        })
        payload = {
            "request_id": req.request_id,
            "status": result.status,
            "reason_code": result.reason_code.value,
            "similarity_score": result.similarity_score,
            "threshold_applied": result.threshold_applied,
            "threshold_version": req.threshold_version,
            "quality": {"selfie": quality_out(result.selfie_quality), "id_photo": quality_out(result.id_photo_quality)},
            "model_version": result.model_version,
        }
        response = {**payload, "signature": self.signer.sign(payload)}
        if result.status == "COMPLETED":  # errors are not cached so a retry can succeed
            self.idempotency.put(key, fp, response)
        return FaceMatchOutcome(response, result)
