"""Server-derived challenge evidence: rebuild every challenge trace from the uploaded frames.

The client sends, per challenge, a burst of timestamped frames. The server assesses each frame itself, measures
the movement, runs the capture-trace state machine and picks the peak frame of each challenge for the downstream
integrity, occlusion and PAD checks. Client-side numbers are never trusted in this mode.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Sequence, Tuple

from liveness_service.core.image import decode_camera_frame
from liveness_service.pipelines.liveness.catalog import CHALLENGE_CATALOG, HEAD_TURN_CHALLENGES
from liveness_service.pipelines.liveness.movement import MovementUnavailable, measure_challenge_movement
from liveness_service.pipelines.liveness.state_machine import DEFAULT_VERIFIER, CaptureTraceVerifier

logger = logging.getLogger(__name__)

TimedFrame = Tuple[float, bytes]
# Blur or a clipped face box can be retried; other reasons reject the challenge.
SKIPPABLE = {"NO_FACE", "FACE_OUT_OF_FRAME", "FACE_NOT_CENTERED", "IMAGE_BLURRY", "LANDMARKS_UNAVAILABLE",
             "POSE_UNAVAILABLE", "LOW_LIGHT", "OVEREXPOSED"}


class ChallengeEvidenceError(ValueError):
    def __init__(self, reason: str, message: str, diagnostics: Dict[str, Any] | None = None):
        super().__init__(message)
        self.reason = reason
        self.diagnostics = diagnostics or {}


@dataclass
class DerivedEvidence:
    step_frames: List[bytes]
    telemetry: Dict[str, Any]
    neutral_assessment: Dict[str, Any]
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)


class ServerEvidenceBuilder:
    def __init__(self, frame_assessor, verifier: CaptureTraceVerifier = DEFAULT_VERIFIER,
                 max_skipped_ratio: float = 0.3, decode: Callable = decode_camera_frame):
        self.frame_assessor = frame_assessor
        self.verifier = verifier
        self.max_skipped_ratio = max_skipped_ratio
        self.decode = decode

    def build(self, neutral: bytes, groups: Sequence[Sequence[TimedFrame]], codes: Sequence[str]) -> DerivedEvidence:
        if len(groups) != len(codes):
            raise ChallengeEvidenceError("CHALLENGE_ORDER_MISMATCH", "One frame group is required per challenge")
        base = self._assess(neutral)
        if base["status"] != "OK":
            raise ChallengeEvidenceError("NEUTRAL_FRAME_UNSUITABLE", base.get("instruction") or "Retake the selfie",
                                         {"reason_code": base["reason_code"]})

        telemetry: Dict[str, Any] = {"neutral_box": base["face"]["box"], "step_boxes": [], "steps": []}
        selected: List[bytes] = []
        diagnostics: List[Dict[str, Any]] = []
        for idx, (code, group) in enumerate(zip(codes, groups, strict=True)):
            spec = CHALLENGE_CATALOG[code]
            trace, candidates, skipped = self._trace(code, group)
            ok, reason, details = self.verifier.evaluate(code, trace)
            diag = {"step_index": idx, "code": code, "reason": reason, "frames": len(group), "skipped": skipped,
                    "threshold": spec["threshold"], "direction": spec["direction"], **details}
            diagnostics.append(diag)
            logger.debug("BACKEND_CHALLENGE_RESULT %s", diag)
            if not ok:
                raise ChallengeEvidenceError(reason, f"Could not confirm '{spec['short_label']}'", diag)
            pick = min if spec["direction"] == "negative" else max
            _, frame, box = pick(candidates, key=lambda c: c[0])
            selected.append(frame)
            telemetry["step_boxes"].append(box)
            telemetry["steps"].append({"code": code, "trace": trace})
        return DerivedEvidence(selected, telemetry, base, diagnostics)

    def _assess(self, data: bytes, *, head_turn: bool = False) -> Dict[str, Any]:
        try:
            image = self.decode(data)
        except Exception as exc:
            raise ChallengeEvidenceError("CORRUPT_IMAGE", "Could not read a captured frame") from exc
        return self.frame_assessor.analyze(image, head_turn=head_turn)

    def _trace(self, code: str, group: Sequence[TimedFrame]):
        metric = CHALLENGE_CATALOG[code]["metric"]
        trace, candidates, skipped = [], [], 0
        head_turn = code in HEAD_TURN_CHALLENGES
        for t_ms, data in group:
            a = self._assess(data, head_turn=head_turn)
            if a["status"] != "OK":
                logger.debug("BACKEND_FRAME_REJECTED code=%s t_ms=%s reason=%s", code, t_ms, a.get("reason_code"))
                if a.get("reason_code") not in SKIPPABLE:
                    raise ChallengeEvidenceError("INVALID_FACE_COUNT" if a.get("reason_code") == "MULTIPLE_FACES"
                                                 else "CHALLENGE_FRAME_UNSUITABLE",
                                                 a.get("instruction") or "Keep your face in view",
                                                 {"code": code, "t_ms": t_ms, "reason_code": a.get("reason_code")})
                skipped += 1
                continue
            try:
                sample = {"t_ms": float(t_ms), **measure_challenge_movement(a, code)}
            except MovementUnavailable:
                logger.debug("BACKEND_FRAME_REJECTED code=%s t_ms=%s reason=MOVEMENT_UNAVAILABLE", code, t_ms)
                skipped += 1
                continue
            if metric == "yaw":
                logger.info("OPENBIOMETRICS_HEAD_TURN code=%s t_ms=%s yaw=%s", code, t_ms, sample["yaw"])
            trace.append(sample)
            candidates.append((sample[metric], data, a["face"]["box"]))
        if group and skipped / len(group) > self.max_skipped_ratio:
            raise ChallengeEvidenceError("CHALLENGE_FRAMES_UNUSABLE", "Keep your face clearly in view",
                                         {"code": code, "frames": len(group), "skipped": skipped})
        if not candidates:
            raise ChallengeEvidenceError("INSUFFICIENT_TRACE", "Keep your face clearly in view", {"code": code})
        return trace, candidates, skipped
