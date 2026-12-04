
from __future__ import annotations

from typing import Optional

from fastapi import HTTPException

from app.core.config import settings
from app.services.face_assessment.occlusion import OcclusionONNXService
from app.services.liveness_challenge import LivenessChallengeManager


_occlusion_service: Optional[OcclusionONNXService] = None
_challenge_manager = LivenessChallengeManager(
    num_challenges=settings.LIVENESS_NUM_CHALLENGES,
    session_ttl_sec=settings.LIVENESS_SESSION_TTL_SEC,
    max_attempts=settings.LIVENESS_MAX_ATTEMPTS,
)


def get_occlusion_service() -> OcclusionONNXService:
    global _occlusion_service
    if _occlusion_service is None:
        model_path = settings.OCCLUSION_FP32_MODEL_PATH
        if not model_path.is_file():
            raise HTTPException(status_code=503, detail=f"Model not found: {model_path.name}")
        try:
            _occlusion_service = OcclusionONNXService(
                model_path=model_path,
                thresholds_path=settings.OCCLUSION_THRESHOLDS_PATH,
                model_version=settings.OCCLUSION_MODEL_VERSION,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Could not load model: {exc}") from exc
    return _occlusion_service


def get_challenge_manager() -> LivenessChallengeManager:
    return _challenge_manager
