"""Passive-first liveness: frame checks, occlusion and quality gate, then passive PAD with step-up on doubt."""
from __future__ import annotations

import secrets
from typing import Any, Callable, Dict, Optional

from PIL import Image

from liveness_service.core.types import FaceBox
from liveness_service.inference.pad_model import PassivePADModel
from liveness_service.pipelines.frame_assessment.assessor import FrameAssessor
from liveness_service.pipelines.frame_assessment.occlusion import OcclusionQualityGate
from liveness_service.pipelines.liveness.catalog import GENERIC_SECURITY_MESSAGE
from liveness_service.pipelines.liveness.challenge_manager import LivenessChallengeManager
from liveness_service.pipelines.liveness.integrity import sha256_bytes


class PassiveLivenessPipeline:
    def __init__(self, occlusion_gate: OcclusionQualityGate, pad_model: PassivePADModel,
                 challenge_manager: LivenessChallengeManager, frame_assessor: Optional[FrameAssessor] = None,
                 num_challenges: int = 3, step_up_rate: float = 0.0,
                 rng: Callable[[], float] = lambda: secrets.SystemRandom().random()):
        """step_up_rate: share of passive passes that still get an active challenge (0 = only on doubt, 1 = always).
        Random step-ups stop an attacker who has learned to beat the passive model from never seeing a challenge."""
        self.occlusion_gate = occlusion_gate
        self.pad_model = pad_model
        self.challenge_manager = challenge_manager
        self.frame_assessor = frame_assessor
        self.num_challenges = num_challenges
        self.step_up_rate = step_up_rate
        self._rng = rng

    def _result(self, status: str, reason: str, message: str, occ: Dict[str, Any], pad: Optional[Dict] = None,
                step_up: Optional[Dict] = None, selfie_sha: Optional[str] = None) -> Dict[str, Any]:
        return {
            "status": status,
            "reason_code": reason,
            "user_message": message,
            "passive_pad": pad,
            "step_up_session": step_up,
            "verified_selfie_sha256": selfie_sha,
            "occlusion": occ,
            "model_version": pad["model_version"] if pad else self.pad_model.model_version,
        }

    def verify(self, image_bytes: bytes, face_box: Optional[FaceBox]) -> Dict[str, Any]:
        """Occlusion and quality gate, then passive PAD. Inconclusive PAD opens a step-up challenge session."""
        occ = self.occlusion_gate.analyze_frame(image_bytes, face_box=face_box)
        if occ["status"] != "OK":
            return self._result("RECAPTURE", occ["reason_code"],
                                occ["instruction"] or "Please adjust your position and try again.", occ)

        pad = self.pad_model.evaluate_frame(image_bytes, face_box=face_box)
        if pad["band"] == "GENUINE":
            if self.step_up_rate >= 1.0 or (self.step_up_rate > 0 and self._rng() < self.step_up_rate):
                reason = "ACTIVE_CHALLENGE_REQUIRED" if self.step_up_rate >= 1.0 else "RANDOM_STEP_UP"
                step_up = self.challenge_manager.create_session(num_challenges=self.num_challenges)
                return self._result("STEP_UP_REQUIRED", reason,
                                    "Passive check passed. Please complete 3 short steps.", occ, pad, step_up)
            return self._result("SUCCESSFUL", "PASSIVE_LIVE_VERIFIED", "Liveness check passed!", occ, pad,
                                selfie_sha=sha256_bytes(image_bytes))
        if pad["band"] == "SUSPECTED_SPOOF":
            return self._result("FAILED", "PASSIVE_PAD_SPOOF", GENERIC_SECURITY_MESSAGE, occ, pad)
        step_up = self.challenge_manager.create_session(num_challenges=self.num_challenges)
        return self._result("STEP_UP_REQUIRED", "PAD_INCONCLUSIVE",
                            "Quick extra verification needed. Please complete 3 short steps.", occ, pad, step_up)

    def verify_capture(self, image: Image.Image, image_bytes: bytes,
                       include_assessment: bool = False) -> Dict[str, Any]:
        """Full server-side path for an uploaded capture: locate and assess the face first, then verify().
        include_assessment adds the frame assessment (landmarks, pose, positioning) for dev tooling."""
        if self.frame_assessor is None:
            raise RuntimeError("Frame assessor is not configured")
        assessment = self.frame_assessor.analyze(image)
        if assessment["status"] != "OK":
            model_version = getattr(self.frame_assessor, "model_version", None)
            result = {"status": "RECAPTURE", "reason_code": assessment["reason_code"],
                      "user_message": assessment["instruction"], "step_up_session": None,
                      "verified_selfie_sha256": None,
                      "model_version": model_version if isinstance(model_version, str) else None}
        else:
            result = self.verify(image_bytes, FaceBox(**assessment["face"]["box"]))
        if include_assessment:
            result["face_assessment"] = assessment
        return result
