"""Local integration only; disabled by default until authentication is implemented."""
import logging
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app.api.deps import (get_face_assessment_service, get_occlusion_service,
                          get_pad_service, get_challenge_manager)
from app.core.config import settings
from app.schemas.captures import CaptureMetadata
from app.services.capture_verification.orchestrator import CaptureVerificationService
from app.services.liveness_challenge.integrity import sha256_bytes
from app.utils.image_processing import decode_camera_frame

router = APIRouter(prefix='/v1/liveness', tags=['Liveness Captures'])
logger = logging.getLogger(__name__)


def process_passive(request, data):
    try:
        image = decode_camera_frame(data)
    except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, 'Invalid or unsupported image') from exc
    try:
        service = CaptureVerificationService(get_face_assessment_service(request))
    except Exception as exc:
        logger.exception('Face assessment initialization failed')
        raise HTTPException(503, 'Face assessment models unavailable') from exc
    assessment = service.assess_frame(image)
    if assessment['status'] != 'OK':
        return {'status': 'RECAPTURE', 'reason_code': assessment['reason_code'],
                'user_message': assessment['instruction'], 'step_up_session': None,
                'verified_selfie_sha256': None}
    pad = get_pad_service()
    if pad is None:
        raise HTTPException(503, 'Passive PAD models unavailable')
    return service.verify_passive(data, assessment, get_occlusion_service(), pad,
                                  get_challenge_manager(), settings.LIVENESS_NUM_CHALLENGES)


@router.post('/captures')
async def process_capture(request: Request, metadata: str = Form(...),
                          neutral_frame: UploadFile = File(...),
                          step_frames: list[UploadFile] | None = File(None)):
    try:
        if not settings.ENABLE_LOCAL_CAPTURE_API:
            raise HTTPException(503, 'Local capture API disabled')
        if len(metadata) > 65536:
            raise HTTPException(413, 'Metadata too large')
        try:
            capture = CaptureMetadata.model_validate_json(metadata)
        except ValidationError as exc:
            raise HTTPException(422, 'Invalid capture metadata') from exc
        if capture.challenge_id is not None:
            raise HTTPException(501, 'Active capture integration pending')
        if step_frames:
            raise HTTPException(400, 'Unexpected challenge frames')
        data = await neutral_frame.read(settings.MAX_IMAGE_BYTES + 1)
        if not data:
            raise HTTPException(400, 'Neutral frame is empty')
        if len(data) > settings.MAX_IMAGE_BYTES:
            raise HTTPException(413, 'Image exceeds maximum upload limit')
        if capture.frame_sha256 != [sha256_bytes(data)]:
            raise HTTPException(400, 'Frame integrity validation failed')
        result = await run_in_threadpool(process_passive, request, data)
        return {'package_id': capture.package_id, 'kyc_session_id': capture.kyc_session_id, **result}
    finally:
        await neutral_frame.close()
        for frame in step_frames or []:
            await frame.close()
