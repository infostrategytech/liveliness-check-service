from app.schemas.liveness import FaceBox
from app.services.liveness_challenge import GENERIC_SECURITY_MESSAGE
from app.services.liveness_challenge.integrity import sha256_bytes


def verify_passive(image_bytes, face_box, occlusion_service, pad_service, challenge_manager, num_challenges):
    occ = occlusion_service.analyze_frame(image_bytes, face_box=face_box)
    if occ["status"] != "OK":
        return {
            "status": "RECAPTURE",
            "reason_code": occ["reason_code"],
            "user_message": occ["instruction"] or "Please adjust your position and try again.",
            "passive_pad": None,
            "step_up_session": None,
            "verified_selfie_sha256": None,
            "occlusion": occ,
            "model_version": pad_service.model_version,
        }

    pad = pad_service.evaluate_frame(image_bytes, face_box=face_box)
    band = pad["band"]
    if band == "GENUINE":
        return {
            "status": "SUCCESSFUL",
            "reason_code": "PASSIVE_LIVE_VERIFIED",
            "user_message": "Liveness check passed!",
            "passive_pad": pad,
            "step_up_session": None,
            "verified_selfie_sha256": sha256_bytes(image_bytes),
            "occlusion": occ,
            "model_version": pad["model_version"],
        }
    if band == "SUSPECTED_SPOOF":
        return {
            "status": "FAILED",
            "reason_code": "PASSIVE_PAD_SPOOF",
            "user_message": GENERIC_SECURITY_MESSAGE,
            "passive_pad": pad,
            "step_up_session": None,
            "verified_selfie_sha256": None,
            "occlusion": occ,
            "model_version": pad["model_version"],
        }

    step_up = challenge_manager.create_session(num_challenges=num_challenges)
    return {
        "status": "STEP_UP_REQUIRED",
        "reason_code": "PAD_INCONCLUSIVE",
        "user_message": "Quick extra verification needed. Please complete 3 short steps.",
        "passive_pad": pad,
        "step_up_session": step_up,
        "verified_selfie_sha256": None,
        "occlusion": occ,
        "model_version": pad["model_version"],
    }



class CaptureVerificationService:
    def __init__(self, face_assessment_service):
        self.face_assessment_service = face_assessment_service

    def assess_frame(self, image):
        return self.face_assessment_service.analyze(image)

    def verify_passive(self, image_bytes, assessment, occlusion_service, pad_service, challenge_manager, num_challenges):
        box = FaceBox(**assessment["face"]["box"])
        return verify_passive(image_bytes, box, occlusion_service, pad_service, challenge_manager, num_challenges)
