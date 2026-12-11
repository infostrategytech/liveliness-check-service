"""Face match use case: load the stored capture, compare with the ID photo, record, sign, cache.

Used by POST /v1/face-match (Backend) and by the development demo, so both run the identical path.
"""
from __future__ import annotations

import base64
import binascii
import logging
from dataclasses import dataclass
from typing import Optional

from botocore.exceptions import BotoCoreError, ClientError

from liveness_service.core.exceptions import ModelUnavailableError
from liveness_service.monitoring.recorder import DecisionRecorder
from liveness_service.pipelines.face_match.pipeline import FaceMatchPipeline
from liveness_service.pipelines.face_match.types import FaceMatchResult, ImageQuality, MatchReason
from liveness_service.schemas.face_match import FaceMatchRequest, FaceMatchResponse
from liveness_service.security.idempotency import IdempotencyStore, fingerprint
from liveness_service.security.signing import ResultSigner
from liveness_service.storage.capture_store import CaptureIntegrityError, CaptureNotFound, CaptureStore

logger = logging.getLogger(__name__)


class InvalidIdPhoto(ValueError):
    """The ID photo field is too large or not valid base64."""


class ModelThresholdConflict(ValueError):
    """The request expects a different deployed model or approved threshold."""


class ShadowNotAllowed(ValueError):
    """A shadow-mode request arrived while FACE_MATCH_SHADOW_ENABLED is off."""


@dataclass
class FaceMatchOutcome:
    response: dict                        # the signed contract payload
    result: Optional[FaceMatchResult]     # full pipeline result (None when served from the idempotency cache)
    cached: bool = False


def quality_out(q: Optional[ImageQuality]) -> Optional[dict]:
    if q is None:
        return None
    return {"ok": q.ok, "sub_reason": q.issue.value if q.issue else None,
            "note": ",".join(q.notes) if q.notes else None}


class FaceMatchService:
    def __init__(self, pipeline: FaceMatchPipeline, store: CaptureStore, signer: ResultSigner,
                 idempotency: IdempotencyStore, recorder: DecisionRecorder, max_id_photo_bytes: int,
                 shadow_enabled: bool = False, max_selfie_bytes: int = 10 * 1024 * 1024,
                 threshold_version: str = "", release_threshold: float | None = None,
                 release_model_version: str = ""):
        self.pipeline = pipeline
        self.store = store
        self.signer = signer
        self.idempotency = idempotency
        self.recorder = recorder
        self.max_id_photo_bytes = max_id_photo_bytes
        self.shadow_enabled = shadow_enabled
        self.max_selfie_bytes = max_selfie_bytes
        pin = (bool(threshold_version), release_threshold is not None, bool(release_model_version))
        if any(pin) and not all(pin):
            raise ValueError("Configure the face-match release model, threshold and threshold version together")
        if release_model_version and release_model_version != pipeline.model_version:
            raise ModelUnavailableError("Loaded face-match model does not match the approved threshold release")
        self.threshold_version = threshold_version
        self.release_threshold = release_threshold

    @staticmethod
    def _decode(b64: str, limit: int, field: str) -> bytes:
        if len(b64) > limit * 4 // 3 + 4:
            raise InvalidIdPhoto(f"{field} exceeds size limit")
        try:
            return base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InvalidIdPhoto(f"{field} is not valid base64") from exc

    def _decode_id_photo(self, b64: Optional[str]) -> Optional[bytes]:
        if not b64:
            return None
        return self._decode(b64, self.max_id_photo_bytes, "id_document.photo_base64")

    def _tech_error(self, threshold: float, detail: str) -> FaceMatchResult:
        return FaceMatchResult(status="ERROR", reason_code=MatchReason.COMPARISON_TECH_ERROR, similarity_score=None,
                               threshold_applied=threshold, selfie_quality=None, id_photo_quality=None,
                               model_version=self.pipeline.model_version, detail=detail)

    def handle(self, req: FaceMatchRequest, idempotency_key: Optional[str] = None) -> FaceMatchOutcome:
        """Raises IdempotencyConflict, InvalidIdPhoto or ShadowNotAllowed; every other failure becomes a typed result."""
        if req.shadow and not self.shadow_enabled:
            raise ShadowNotAllowed("Shadow mode is not enabled")
        key = idempotency_key or req.request_id
        # Preserve fingerprints from earlier versions when the optional model pin is absent.
        body = req.model_dump(mode="json")
        if req.expected_model_version is None:
            body.pop("expected_model_version")
        fp = fingerprint(body)
        reservation = self.idempotency.reserve(key, fp)
        if reservation.response is not None:
            return FaceMatchOutcome(self._signed(reservation.response), None, cached=True)
        owner = reservation.owner
        assert owner is not None
        try:
            if req.expected_model_version and req.expected_model_version != self.pipeline.model_version:
                raise ModelThresholdConflict("Requested model version is unavailable")
            if not req.shadow and self.threshold_version and (
                req.threshold_version != self.threshold_version or req.threshold != self.release_threshold
            ):
                raise ModelThresholdConflict("Threshold or threshold version is incompatible with the active model")
            outcome = self._compare(req)
            if outcome.response["status"] == "COMPLETED":
                payload = {k: v for k, v in outcome.response.items() if k != "signature"}
                self.idempotency.complete(key, fp, owner, payload)
            return outcome
        finally:
            self.idempotency.release(key, fp, owner)

    def _signed(self, payload: dict) -> dict:
        # Older entries may include a signature or omit nullable response fields.
        body = FaceMatchResponse.model_validate({**payload, "signature": ""}).model_dump(exclude={"signature"})
        return {**body, "signature": self.signer.sign(body)}

    def _compare(self, req: FaceMatchRequest) -> FaceMatchOutcome:
        id_photo = self._decode_id_photo(req.id_document.photo_base64)
        shadow_selfie = (self._decode(req.selfie_base64, self.max_selfie_bytes, "selfie_base64")
                         if req.selfie_base64 is not None else None)
        try:
            selfie = shadow_selfie if shadow_selfie is not None else self.store.get(
                req.capture_ref, expected_sha256=req.capture_sha256)
            result = self.pipeline.compare(selfie, id_photo, req.threshold)
        except CaptureNotFound:
            result = self._tech_error(req.threshold, "capture_not_found")
        except CaptureIntegrityError:
            logger.warning("face_match.capture_integrity_failed", extra={"kyc_session_id": req.kyc_session_id})
            result = self._tech_error(req.threshold, "capture_integrity_failed")
        except (OSError, BotoCoreError, ClientError):
            logger.warning("face_match.capture_storage_unavailable")
            result = self._tech_error(req.threshold, "capture_storage_unavailable")

        self.recorder.face_match(result, {
            "request_id": req.request_id, "kyc_session_id": req.kyc_session_id, "id_type": req.id_document.type,
            "id_provider": req.id_document.provider, "threshold_version": req.threshold_version,
            "detail": result.detail, "shadow": req.shadow,
            "selfie_source": "request" if shadow_selfie is not None else "capture_ref",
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
            "shadow": req.shadow,  # shadow results are for comparison only and must not drive a KYC decision
        }
        return FaceMatchOutcome(self._signed(payload), result)
