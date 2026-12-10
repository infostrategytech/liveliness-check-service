"""Liveness use case behind the central capture endpoint (POST /v1/liveness/captures).

One entry point, two stages, chosen by the package's challenge_id:
  * null     passive stage: frame checks, occlusion and quality gate, passive PAD; returns a challenge session,
             bound to this KYC session and this neutral frame
  * set      active stage: the answer to that challenge, verified against the session, nonce, binding and frames
A verified capture is stored and returned as capture_ref for face match.

Active evidence comes in two forms. Server-derived (challenge_evidence.groups) is the standard: a timestamped
frame burst per challenge, measured by the server. Client traces are legacy and off unless explicitly allowed.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import uuid
from copy import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image, UnidentifiedImageError

from liveness_service.core.image import decode_camera_frame
from liveness_service.monitoring.recorder import DecisionRecorder
from liveness_service.pipelines.liveness.challenge_manager import LivenessChallengeManager
from liveness_service.pipelines.liveness.evidence import ChallengeEvidenceError, ServerEvidenceBuilder
from liveness_service.pipelines.liveness.passive import PassiveLivenessPipeline
from liveness_service.schemas.captures import CaptureMetadata
from liveness_service.storage.capture_store import CaptureStore

logger = logging.getLogger(__name__)


class CaptureRejected(Exception):
    """The package itself is malformed or tampered with; maps to a 4xx response."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class ActiveEvidencePolicy:
    allow_client_traces: bool = False
    max_frames_per_step: int = 45
    max_step_duration_ms: float = 10_000
    expose_diagnostics: bool = False

    @classmethod
    def from_settings(cls, s) -> "ActiveEvidencePolicy":
        return cls(s.LIVENESS_ALLOW_CLIENT_TRACES, s.LIVENESS_MAX_FRAMES_PER_STEP,
                   s.LIVENESS_MAX_STEP_DURATION_MS, s.LIVENESS_EXPOSE_DIAGNOSTICS and not s.is_production)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class LivenessService:
    def __init__(self, passive: PassiveLivenessPipeline, challenge_manager: LivenessChallengeManager,
                 store: CaptureStore, recorder: DecisionRecorder,
                 evidence_builder: Optional[ServerEvidenceBuilder] = None,
                 policy: ActiveEvidencePolicy = ActiveEvidencePolicy()):
        self.passive = passive
        self.challenge_manager = challenge_manager
        self.store = store
        self.recorder = recorder
        self.evidence_builder = evidence_builder
        self.policy = policy

    def with_challenge_store(self, store) -> "LivenessService":
        """Keep models shared and scope mutable challenge state to one Redis transaction."""
        service = copy(self)
        service.challenge_manager = copy(self.challenge_manager)
        service.challenge_manager.store = store
        service.passive = copy(self.passive)
        service.passive.challenge_manager = service.challenge_manager
        return service

    def process(self, meta: CaptureMetadata, neutral: bytes, steps: Sequence[bytes]) -> Dict[str, Any]:
        result = self.evaluate(meta, neutral, steps)
        self.store_result(meta, neutral, result)
        self.record(meta, result)
        return result

    def evaluate(self, meta: CaptureMetadata, neutral: bytes, steps: Sequence[bytes]) -> Dict[str, Any]:
        if meta.frame_sha256 != [_sha(neutral), *(_sha(s) for s in steps)]:
            raise CaptureRejected(400, "Frame integrity validation failed")
        if meta.challenge_id is None:
            if steps:
                raise CaptureRejected(400, "Challenge frames sent without a challenge_id")
            result, stage = self._passive(meta, neutral), "passive"
        else:
            result, stage = self._active(meta, neutral, steps), "challenge"
        return {"package_id": meta.package_id, "kyc_session_id": meta.kyc_session_id, "stage": stage, **result}

    def store_result(self, meta: CaptureMetadata, neutral: bytes, result: dict) -> None:
        if result.get("status") == "SUCCESSFUL":
            key = "cap_" + re.sub(r"[^A-Za-z0-9_-]", "", meta.package_id)[:48] + "_" + uuid.uuid4().hex
            result["capture_ref"] = self.store.put(key, neutral)
            result["capture_sha256"] = _sha(neutral)

    def record(self, meta: CaptureMetadata, result: dict) -> None:
        self.recorder.liveness(result["stage"], result, {"kyc_session_id": meta.kyc_session_id,
                                                        "package_id": meta.package_id})

    # Passive checks
    def _passive(self, meta: CaptureMetadata, neutral: bytes) -> Dict[str, Any]:
        try:
            image = decode_camera_frame(neutral)
        except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise CaptureRejected(400, "Invalid or unsupported image") from exc
        result = self.passive.verify_capture(image, neutral, include_assessment=self.policy.expose_diagnostics)
        session = result.get("step_up_session")
        if session and session.get("session_id"):
            # Bind the challenge to the KYC session and neutral frame.
            self.challenge_manager.bind_session(session["session_id"], meta.kyc_session_id, _sha(neutral))
        return result

    # Active checks
    def _active(self, meta: CaptureMetadata, neutral: bytes, steps: Sequence[bytes]) -> Dict[str, Any]:
        if not meta.challenge_nonce or meta.challenge_evidence is None:
            raise CaptureRejected(422, "challenge_nonce and challenge_evidence are required with a challenge_id")
        if not steps:
            raise CaptureRejected(400, "Challenge package has no step_frames")
        binding = (meta.kyc_session_id, _sha(neutral))
        if meta.challenge_evidence.groups is not None:
            return self._active_server(meta, neutral, steps, binding)
        if not self.policy.allow_client_traces:
            raise CaptureRejected(422, "challenge_evidence.groups is required: send a frame burst per challenge")
        ev = meta.challenge_evidence
        return self.challenge_manager.verify_submission(
            session_id=meta.challenge_id,
            nonce=meta.challenge_nonce,
            neutral_bytes=neutral,
            step_frames_bytes=list(steps),
            telemetry={"neutral_box": ev.neutral_box, "step_boxes": ev.step_boxes, "steps": ev.steps},
            occlusion_service=self.passive.occlusion_gate,
            pad_service=self.passive.pad_model,
            trace_source="client",
            binding=binding,
        )

    def _active_server(self, meta: CaptureMetadata, neutral: bytes, steps: Sequence[bytes], binding) -> Dict[str, Any]:
        if self.evidence_builder is None:
            raise CaptureRejected(503, "Server-derived challenge evidence is not configured")
        codes = self.challenge_manager.challenges_for(meta.challenge_id)
        if codes is None:
            # Let the session store return the standard invalid-session result.
            return self.challenge_manager.reject_evidence(meta.challenge_id, meta.challenge_nonce, "INVALID_SESSION",
                                                          "", {}, binding=binding)
        groups = self._split_groups(meta.challenge_evidence.groups, steps, len(codes))
        logger.debug("BACKEND_ACTIVE_RECEIVED codes=%s frame_counts=%s", codes, [len(g) for g in groups])
        try:
            derived = self.evidence_builder.build(neutral, groups, codes)
        except ChallengeEvidenceError as exc:
            logger.debug("BACKEND_ACTIVE_REJECTED reason=%s diagnostics=%s", exc.reason, exc.diagnostics)
            details = {"challenge_diagnostics": exc.diagnostics} if self.policy.expose_diagnostics else {}
            return self.challenge_manager.reject_evidence(
                meta.challenge_id, meta.challenge_nonce, exc.reason,
                f"{exc} Please follow each prompt clearly.", details, binding=binding)
        result = self.challenge_manager.verify_submission(
            session_id=meta.challenge_id,
            nonce=meta.challenge_nonce,
            neutral_bytes=neutral,
            step_frames_bytes=derived.step_frames,
            telemetry=derived.telemetry,
            occlusion_service=self.passive.occlusion_gate,
            pad_service=self.passive.pad_model,
            trace_source="server",
            binding=binding,
        )
        if self.policy.expose_diagnostics:
            result.setdefault("details", {})["challenge_diagnostics"] = derived.diagnostics
        return result

    def _split_groups(self, groups: List[List[float]], steps: Sequence[bytes], n_codes: int):
        p = self.policy
        if len(groups) != n_codes:
            raise CaptureRejected(400, "One frame group is required per challenge")
        if sum(len(g) for g in groups) != len(steps):
            raise CaptureRejected(400, "Challenge frame count does not match the groups")
        out, offset = [], 0
        for g in groups:
            if not 3 <= len(g) <= p.max_frames_per_step:
                raise CaptureRejected(400, f"Each challenge needs 3 to {p.max_frames_per_step} frames")
            if (any(not math.isfinite(t) or t < 0 or t > p.max_step_duration_ms for t in g)
                    or any(b <= a for a, b in zip(g, g[1:], strict=False))):
                raise CaptureRejected(400, "Invalid frame timestamps")
            out.append(list(zip(g, steps[offset:offset + len(g)], strict=True)))
            offset += len(g)
        return out



# """Liveness use case behind the central capture endpoint (POST /v1/liveness/captures).

# One entry point, two stages, chosen by the package's challenge_id:
#   * null     passive stage: frame checks, occlusion and quality gate, passive PAD; returns a challenge session,
#              bound to this KYC session and this neutral frame
#   * set      active stage: the answer to that challenge, verified against the session, nonce, binding and frames
# A verified capture is stored and returned as capture_ref for face match.

# Active evidence comes in two forms. Server-derived (challenge_evidence.groups) is the standard: a timestamped
# frame burst per challenge, measured by the server. Client traces are legacy and off unless explicitly allowed.
# """
# from __future__ import annotations

# import hashlib
# import math
# import re
# import uuid
# from dataclasses import dataclass
# from typing import Any, Dict, List, Optional, Sequence

# from PIL import Image, UnidentifiedImageError

# from liveness_service.core.image import decode_camera_frame
# from liveness_service.monitoring.recorder import DecisionRecorder
# from liveness_service.pipelines.liveness.challenge_manager import LivenessChallengeManager
# from liveness_service.pipelines.liveness.evidence import ChallengeEvidenceError, ServerEvidenceBuilder
# from liveness_service.pipelines.liveness.passive import PassiveLivenessPipeline
# from liveness_service.schemas.captures import CaptureMetadata
# from liveness_service.storage.capture_store import CaptureStore


# class CaptureRejected(Exception):
#     """The package itself is malformed or tampered with; maps to a 4xx response."""

#     def __init__(self, status_code: int, detail: str):
#         super().__init__(detail)
#         self.status_code = status_code
#         self.detail = detail


# @dataclass(frozen=True)
# class ActiveEvidencePolicy:
#     allow_client_traces: bool = False
#     max_frames_per_step: int = 45
#     max_step_duration_ms: float = 10_000
#     expose_diagnostics: bool = False

#     @classmethod
#     def from_settings(cls, s) -> "ActiveEvidencePolicy":
#         return cls(s.LIVENESS_ALLOW_CLIENT_TRACES, s.LIVENESS_MAX_FRAMES_PER_STEP,
#                    s.LIVENESS_MAX_STEP_DURATION_MS, s.LIVENESS_EXPOSE_DIAGNOSTICS and not s.is_production)


# def _sha(data: bytes) -> str:
#     return hashlib.sha256(data).hexdigest()


# class LivenessService:
#     def __init__(self, passive: PassiveLivenessPipeline, challenge_manager: LivenessChallengeManager,
#                  store: CaptureStore, recorder: DecisionRecorder,
#                  evidence_builder: Optional[ServerEvidenceBuilder] = None,
#                  policy: ActiveEvidencePolicy = ActiveEvidencePolicy()):
#         self.passive = passive
#         self.challenge_manager = challenge_manager
#         self.store = store
#         self.recorder = recorder
#         self.evidence_builder = evidence_builder
#         self.policy = policy

#     def process(self, meta: CaptureMetadata, neutral: bytes, steps: Sequence[bytes]) -> Dict[str, Any]:
#         if meta.frame_sha256 != [_sha(neutral), *(_sha(s) for s in steps)]:
#             raise CaptureRejected(400, "Frame integrity validation failed")
#         if meta.challenge_id is None:
#             if steps:
#                 raise CaptureRejected(400, "Challenge frames sent without a challenge_id")
#             result, stage = self._passive(meta, neutral), "passive"
#         else:
#             result, stage = self._active(meta, neutral, steps), "challenge"

#         if result.get("status") == "SUCCESSFUL":
#             key = "cap_" + re.sub(r"[^A-Za-z0-9_-]", "", meta.package_id)[:48] + "_" + uuid.uuid4().hex[:8]
#             result["capture_ref"] = self.store.put(key, neutral)
#             result["capture_sha256"] = _sha(neutral)
#         self.recorder.liveness(stage, result, {"kyc_session_id": meta.kyc_session_id, "package_id": meta.package_id})
#         return {"package_id": meta.package_id, "kyc_session_id": meta.kyc_session_id, "stage": stage, **result}

#     # Passive checks
#     def _passive(self, meta: CaptureMetadata, neutral: bytes) -> Dict[str, Any]:
#         try:
#             image = decode_camera_frame(neutral)
#         except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
#             raise CaptureRejected(400, "Invalid or unsupported image") from exc
#         result = self.passive.verify_capture(image, neutral, include_assessment=self.policy.expose_diagnostics)
#         session = result.get("step_up_session")
#         if session and session.get("session_id"):
#             # Bind the challenge to the KYC session and neutral frame.
#             self.challenge_manager.bind_session(session["session_id"], meta.kyc_session_id, _sha(neutral))
#         return result

#     # Active checks
#     def _active(self, meta: CaptureMetadata, neutral: bytes, steps: Sequence[bytes]) -> Dict[str, Any]:
#         if not meta.challenge_nonce or meta.challenge_evidence is None:
#             raise CaptureRejected(422, "challenge_nonce and challenge_evidence are required with a challenge_id")
#         if not steps:
#             raise CaptureRejected(400, "Challenge package has no step_frames")
#         binding = (meta.kyc_session_id, _sha(neutral))
#         if meta.challenge_evidence.groups is not None:
#             return self._active_server(meta, neutral, steps, binding)
#         if not self.policy.allow_client_traces:
#             raise CaptureRejected(422, "challenge_evidence.groups is required: send a frame burst per challenge")
#         ev = meta.challenge_evidence
#         return self.challenge_manager.verify_submission(
#             session_id=meta.challenge_id,
#             nonce=meta.challenge_nonce,
#             neutral_bytes=neutral,
#             step_frames_bytes=list(steps),
#             telemetry={"neutral_box": ev.neutral_box, "step_boxes": ev.step_boxes, "steps": ev.steps},
#             occlusion_service=self.passive.occlusion_gate,
#             pad_service=self.passive.pad_model,
#             trace_source="client",
#             binding=binding,
#         )

#     def _active_server(self, meta: CaptureMetadata, neutral: bytes, steps: Sequence[bytes], binding) -> Dict[str, Any]:
#         if self.evidence_builder is None:
#             raise CaptureRejected(503, "Server-derived challenge evidence is not configured")
#         codes = self.challenge_manager.challenges_for(meta.challenge_id)
#         if codes is None:
#             # Let the session store return the standard invalid-session result.
#             return self.challenge_manager.reject_evidence(meta.challenge_id, meta.challenge_nonce, "INVALID_SESSION",
#                                                           "", {}, binding=binding)
#         groups = self._split_groups(meta.challenge_evidence.groups, steps, len(codes))
#         try:
#             derived = self.evidence_builder.build(neutral, groups, codes)
#         except ChallengeEvidenceError as exc:
#             details = {"challenge_diagnostics": exc.diagnostics} if self.policy.expose_diagnostics else {}
#             return self.challenge_manager.reject_evidence(
#                 meta.challenge_id, meta.challenge_nonce, exc.reason,
#                 f"{exc} Please follow each prompt clearly.", details, binding=binding)
#         result = self.challenge_manager.verify_submission(
#             session_id=meta.challenge_id,
#             nonce=meta.challenge_nonce,
#             neutral_bytes=neutral,
#             step_frames_bytes=derived.step_frames,
#             telemetry=derived.telemetry,
#             occlusion_service=self.passive.occlusion_gate,
#             pad_service=self.passive.pad_model,
#             trace_source="server",
#             binding=binding,
#         )
#         if self.policy.expose_diagnostics:
#             result.setdefault("details", {})["challenge_diagnostics"] = derived.diagnostics
#         return result

#     def _split_groups(self, groups: List[List[float]], steps: Sequence[bytes], n_codes: int):
#         p = self.policy
#         if len(groups) != n_codes:
#             raise CaptureRejected(400, "One frame group is required per challenge")
#         if sum(len(g) for g in groups) != len(steps):
#             raise CaptureRejected(400, "Challenge frame count does not match the groups")
#         out, offset = [], 0
#         for g in groups:
#             if not 3 <= len(g) <= p.max_frames_per_step:
#                 raise CaptureRejected(400, f"Each challenge needs 3 to {p.max_frames_per_step} frames")
#             if (any(not math.isfinite(t) or t < 0 or t > p.max_step_duration_ms for t in g)
#                     or any(b <= a for a, b in zip(g, g[1:], strict=False))):
#                 raise CaptureRejected(400, "Invalid frame timestamps")
#             out.append(list(zip(g, steps[offset:offset + len(g)], strict=True)))
#             offset += len(g)
#         return out
