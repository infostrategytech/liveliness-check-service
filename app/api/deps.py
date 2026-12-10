from __future__ import annotations

from typing import Optional

from fastapi import HTTPException

from app.core.config import settings
from app.services.anti_spoofing import PassivePADService
from app.services.face_assessment.occlusion import OcclusionONNXService
from app.services.liveness_challenge import LivenessChallengeManager


_occlusion_service: Optional[OcclusionONNXService] = None
_pad_service: Optional[PassivePADService] = None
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


def get_pad_service() -> Optional[PassivePADService]:
    global _pad_service
    if _pad_service is None:
        has_any = settings.PAD_V2_MODEL_PATH.is_file() or settings.PAD_V1SE_MODEL_PATH.is_file()
        if not has_any:
            return None
        _pad_service = PassivePADService(
            v2_model_path=settings.PAD_V2_MODEL_PATH,
            v1se_model_path=settings.PAD_V1SE_MODEL_PATH,
            live_threshold=settings.PAD_LIVE_THRESHOLD,
            spoof_threshold=settings.PAD_SPOOF_THRESHOLD,
            model_version=settings.PAD_MODEL_VERSION,
        )
    return _pad_service


def get_challenge_manager() -> LivenessChallengeManager:
    return _challenge_manager


from threading import Lock
from app.services.face_detection.detector import FaceDetectionService
from app.services.facial_landmarks.extractor import FacialLandmarkService
from app.services.face_assessment.assessment import FaceAssessmentService

init_lock = Lock()


def get_face_assessment_service(request):
    with init_lock:
        service = getattr(request.app.state, 'frame_service', None)
        if service is None:
            detector = FaceDetectionService(settings.FACE_DETECTOR_MODEL_PATH, settings.MIN_FACE_DETECTION_CONFIDENCE)
            try:
                landmarker = FacialLandmarkService(settings.FACE_LANDMARKER_MODEL_PATH, settings.MIN_FACE_DETECTION_CONFIDENCE, settings.MIN_FACE_PRESENCE_CONFIDENCE)
            except Exception:
                detector.close()
                raise
            service = request.app.state.frame_service = FaceAssessmentService(detector, landmarker)
        return service


