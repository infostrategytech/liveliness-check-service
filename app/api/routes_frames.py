import logging
from threading import Lock

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.services.face_detection.detector import FaceDetectionService
from app.services.facial_landmarks.extractor import FacialLandmarkService
from app.services.face_assessment.assessment import FaceAssessmentService
from app.utils.image_processing import decode_camera_frame

router = APIRouter(prefix='/api/frames', tags=['face assessment'])
logger = logging.getLogger(__name__)
init_lock = Lock()


def get_frame_service(request):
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


def process_frame(request, data):
    try:
        image = decode_camera_frame(data)
    except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, 'Invalid or unsupported image') from exc
    try:
        service = get_frame_service(request)
    except Exception as exc:
        logger.exception('Frame model initialization failed')
        raise HTTPException(503, 'Face assessment models unavailable') from exc
    try:
        return service.analyze(image)
    except Exception as exc:
        logger.exception('Frame inference failed')
        raise HTTPException(500, 'Frame assessment failed') from exc


@router.post('/analyze')
async def analyze_frame(request: Request, image: UploadFile = File(...)):
    try:
        data = await image.read(settings.MAX_IMAGE_BYTES + 1)
    finally:
        await image.close()
    if not data:
        raise HTTPException(400, 'Image is empty')
    if len(data) > settings.MAX_IMAGE_BYTES:
        raise HTTPException(413, 'Image exceeds maximum upload limit')
    return await run_in_threadpool(process_frame, request, data)
