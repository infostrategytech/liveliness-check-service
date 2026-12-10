"""Local integration only; disabled by default until authentication is implemented."""
import logging
import math
from app.services.capture_verification.active import derive_evidence, ChallengeEvidenceError
from app.services.liveness_challenge.movement_metrics import measure
from app.services.liveness_challenge.state_machine import evaluate_capture_trace, challenge_instruction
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


def process_passive(request, data, debug=False, force_active=False):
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
        logger.info('Capture assessment rejected: reason=%s positioning=%s', assessment.get('reason_code'), assessment.get('positioning'))
        return {**({'face_assessment': assessment} if debug else {}),
                'status': 'RECAPTURE', 'reason_code': assessment['reason_code'],
                'user_message': assessment['instruction'], 'step_up_session': None,
                'verified_selfie_sha256': None}
    pad = get_pad_service()
    if pad is None:
        raise HTTPException(503, 'Passive PAD models unavailable')
    result = service.verify_passive(data, assessment, get_occlusion_service(), pad,
                                  get_challenge_manager(), 3)
    logger.info('Passive capture result: status=%s reason=%s force_active=%s', result.get('status'), result.get('reason_code'), force_active)
    if force_active and result['status'] == 'SUCCESSFUL':
        result.update(status='STEP_UP_REQUIRED', reason_code='ACTIVE_VERIFICATION_REQUIRED',
                      user_message='Complete all three liveness challenges.', verified_selfie_sha256=None,
                      step_up_session=get_challenge_manager().create_session(num_challenges=3))
    if debug:
        result["face_assessment"] = assessment
    return result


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
        if capture.challenge_id is None and step_frames:
            raise HTTPException(400, 'Unexpected challenge frames')
        data = await neutral_frame.read(settings.MAX_IMAGE_BYTES + 1)
        if not data:
            raise HTTPException(400, 'Neutral frame is empty')
        if len(data) > settings.MAX_IMAGE_BYTES:
            raise HTTPException(413, 'Image exceeds maximum upload limit')
        evidence = []
        if len(step_frames or []) > 270:
            raise HTTPException(413, 'Too many challenge frames')
        total = len(data)
        for frame in step_frames or []:
            chunk = await frame.read(settings.MAX_IMAGE_BYTES + 1)
            total += len(chunk)
            if not chunk or len(chunk) > settings.MAX_IMAGE_BYTES or total > 40 * 1024 * 1024:
                raise HTTPException(413, 'Challenge evidence exceeds limit')
            evidence.append(chunk)
        if capture.frame_sha256 != [sha256_bytes(b) for b in [data, *evidence]]:
            raise HTTPException(400, 'Frame integrity validation failed')
        if request.query_params.get('guidance') == '1':
            if request.query_params.get('debug') != '1' or capture.challenge_id is not None or evidence:
                raise HTTPException(400, 'Invalid local guidance request')
            try:
                image = decode_camera_frame(data)
                assessment = await run_in_threadpool(get_face_assessment_service(request).analyze, image)
            except (ValueError, OSError) as exc:
                raise HTTPException(400, 'Invalid guidance image') from exc
            try:
                movement = measure(assessment) if assessment['status'] == 'OK' else None
            except ValueError as exc:
                raise HTTPException(400, 'Invalid movement landmarks') from exc
            response = {'status': 'GUIDANCE_ONLY', 'face_assessment': assessment,
                        'user_message': assessment['instruction'], 'movement': movement}
            # Client history is advisory ONLY. Final submission derives all samples from pixels.
            code = capture.telemetry.get('code')
            if movement is not None and code is not None:
                from app.services.liveness_challenge.catalog import CHALLENGE_CATALOG
                trace = capture.telemetry.get('trace', [])
                if code not in CHALLENGE_CATALOG or not isinstance(trace, list) or len(trace)>44:
                    raise HTTPException(400, 'Invalid guidance trace')
                try:
                    ok, reason, details = evaluate_capture_trace(code, [*trace, {'t_ms':capture.telemetry['t_ms'], **movement}])
                except (KeyError, TypeError, ValueError) as exc:
                    raise HTTPException(400, 'Invalid guidance measurements') from exc
                response.update(movement_complete=ok, reason_code=reason, challenge_diagnostics=details, user_message=challenge_instruction(code, reason, details))
            return response
        if capture.challenge_id is not None:
            result = await run_in_threadpool(process_active, request, capture, data, evidence)
        else:
            result = await run_in_threadpool(process_passive, request, data,
                                             request.query_params.get("debug") == "1",
                                             True)
            session = result.get('step_up_session')
            if session and session.get('nonce'):
                from app.services.liveness_challenge.catalog import SERVER_CHALLENGE_CATALOG
                session['challenges'] = [dict(SERVER_CHALLENGE_CATALOG[c['code']]) for c in session['challenges']]
                get_challenge_manager().store.bind_capture(session['session_id'], capture.kyc_session_id, sha256_bytes(data))
        return {'package_id': capture.package_id, 'kyc_session_id': capture.kyc_session_id, **result}
    finally:
        await neutral_frame.close()
        for frame in step_frames or []:
            await frame.close()


def process_active(request, capture, neutral, evidence):
    manager = get_challenge_manager()
    nonce = capture.telemetry.get('nonce')
    codes = manager.store.capture_challenges(capture.challenge_id, nonce, capture.kyc_session_id, sha256_bytes(neutral))
    if not codes:
        raise HTTPException(400, 'Invalid, expired or mismatched challenge session')
    groups = capture.telemetry.get('groups')
    if not isinstance(groups, list) or len(groups) != len(codes):
        raise HTTPException(400, 'Invalid challenge groups')
    offset = 0
    batches = []
    for group in groups:
        if not isinstance(group, list) or not 3 <= len(group) <= 45:
            raise HTTPException(400, 'Invalid challenge sample count')
        if any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 or t > 10000 for t in group) or any(b <= a for a,b in zip(group, group[1:])):
            raise HTTPException(400, 'Invalid sample timestamps')
        batches.append(list(zip(group, evidence[offset:offset+len(group)])))
        offset += len(group)
    if offset != len(evidence):
        raise HTTPException(400, 'Challenge frame count mismatch')
    pad = get_pad_service()
    if pad is None:
        raise HTTPException(503, 'Passive PAD models unavailable')
    try:
        selected, telemetry, base = derive_evidence(get_face_assessment_service(request), neutral, batches, codes, debug=request.query_params.get("debug") == "1")
    except (ValueError, OSError, KeyError) as exc:
        sess, error = manager.store.consume_attempt(capture.challenge_id, nonce, 'active_local')
        result = error or manager.store.reject(sess, 'CHALLENGE_EVIDENCE_INVALID', str(exc), False, {}, 'active_local')
        if request.query_params.get('debug') == '1' and isinstance(exc, ChallengeEvidenceError):
            result['challenge_diagnostics'] = exc.diagnostics
        return result
    result = manager.verify_submission(capture.challenge_id, nonce, neutral, selected, telemetry,
                                       get_occlusion_service(), pad, server_derived=True)
    if request.query_params.get('debug') == '1':
        result['face_assessment'] = base
    result['passive_pad'] = result.get('details', {}).get('passive_pad')
    return result
