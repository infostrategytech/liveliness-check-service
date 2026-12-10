
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from liveness_service.core.face_crop import crop_face_square_padded
from liveness_service.core.image import load_rgb_image
from liveness_service.core.types import parse_face_box
from liveness_service.inference.pad_model import PassivePADModel
from liveness_service.pipelines.frame_assessment.occlusion import OcclusionQualityGate
from liveness_service.pipelines.liveness.catalog import (
    CHALLENGE_CATALOG,
    GENERIC_SECURITY_MESSAGE,
    POSE_CHALLENGES,
)
from liveness_service.pipelines.liveness.integrity import (
    check_motion_and_continuity,
    compute_dhash,
    find_within_session_duplicate,
    pose_pixel_delta,
    sha256_bytes,
)
from liveness_service.pipelines.liveness.occlusion_gate import check_session_occlusions
from liveness_service.pipelines.liveness.session_store import InMemorySessionStore, build_liveness_result
from liveness_service.pipelines.liveness.state_machine import DEFAULT_VERIFIER, CaptureTraceVerifier
from liveness_service.pipelines.liveness.trace_verifier import evaluate_step_trace

SECURITY_TRACE_REASONS = ("INVALID_TIMESTAMPS", "CHALLENGE_TOO_FAST", "MULTIPLE_FACES_DURING_CHALLENGE",
                          "INVALID_FACE_COUNT")


class LivenessChallengeManager:

    """Issues randomized active-liveness challenges and verifies the submitted evidence.

    The session store is injected so a shared (Redis) store can replace the in-memory one.
    """

    def __init__(self, num_challenges: int = 3, session_ttl_sec: int = 600, max_attempts: int = 3,
                 store: Optional[InMemorySessionStore] = None,
                 capture_verifier: CaptureTraceVerifier = DEFAULT_VERIFIER):
        self.capture_verifier = capture_verifier
        self.store = store or InMemorySessionStore(
            num_challenges=num_challenges,
            session_ttl_sec=session_ttl_sec,
            max_attempts=max_attempts,
        )

    def create_session(self, num_challenges: Optional[int] = None) -> Dict[str, Any]:
        return self.store.create(num_challenges=num_challenges)

    def bind_session(self, session_id: str, kyc_session_id: str, capture_sha256: str) -> bool:
        return self.store.bind(session_id, kyc_session_id, capture_sha256)

    def challenges_for(self, session_id: str) -> Optional[list]:
        return self.store.challenges_for(session_id)

    # Streamed steps: measured as they arrive, kept in the session, used by the final package.
    def check_step(self, session_id: str, nonce: str, binding: tuple) -> Optional[str]:
        return self.store.check_open(session_id, nonce, binding)

    def accept_step(self, session_id: str, idx: int, evidence) -> None:
        self.store.put_step(session_id, idx, evidence)

    def fail_step(self, session_id: str) -> int:
        return self.store.step_failed(session_id)

    def cached_steps(self, session_id: str) -> dict:
        return self.store.cached_steps(session_id)

    def reject_evidence(self, session_id: str, nonce: str, reason: str, message: str,
                        details: Dict[str, Any], binding: Optional[tuple] = None,
                        mver: str = "liveness_v1.0.0") -> Dict[str, Any]:
        """Count a failed attempt when the evidence could not even be derived (no trace, unusable frames)."""
        sess, early_err = self.store.consume_attempt(session_id, nonce, mver, binding=binding)
        if early_err is not None:
            return early_err
        is_sec = reason in SECURITY_TRACE_REASONS
        return self.store.reject(sess, reason, message, is_sec, details, mver)

    def verify_submission(
        self,
        session_id: str,
        nonce: str,
        neutral_bytes: bytes,
        step_frames_bytes: Sequence[bytes],
        telemetry: Dict[str, Any],
        occlusion_service: Optional[OcclusionQualityGate] = None,
        pad_service: Optional[PassivePADModel] = None,
        trace_source: str = "client",
        binding: Optional[tuple] = None,
    ) -> Dict[str, Any]:
        """trace_source: "server" when the traces were derived from frames by ServerEvidenceBuilder (judged by the
        capture-trace state machine), "client" for legacy client-measured traces."""
        mver = occlusion_service.model_version if occlusion_service else "liveness_v1.0.0"
        sess, early_err = self.store.consume_attempt(session_id, nonce, mver, binding=binding)
        if early_err is not None:
            return early_err

        expected = list(sess.challenges)
        if len(step_frames_bytes) != len(expected):
            return self.store.reject(sess, "INCOMPLETE_EVIDENCE", GENERIC_SECURITY_MESSAGE, True, {"expected": len(expected)}, mver)

        try:
            n_img = load_rgb_image(neutral_bytes)
            s_imgs = [load_rgb_image(b) for b in step_frames_bytes]
        except Exception as exc:
            return self.store.reject(sess, "CORRUPT_IMAGE", "Could not read captured image. Please try again.", False, {"error": str(exc)}, mver)

        n_box = parse_face_box(telemetry.get("neutral_box"))
        s_boxes = ([parse_face_box(b) for b in (telemetry.get("step_boxes") or [])] + [None] * len(s_imgs))[: len(s_imgs)]
        n_crop = crop_face_square_padded(n_img, box=n_box)
        s_crops = [crop_face_square_padded(im, box=bx) for im, bx in zip(s_imgs, s_boxes, strict=True)]

        shas = [sha256_bytes(b) for b in [neutral_bytes, *step_frames_bytes]]
        dhashes = [compute_dhash(c) for c in [n_crop, *s_crops]]
        if dup := find_within_session_duplicate(shas, dhashes, [n_crop, *s_crops]):
            return self.store.reject(sess, "DUPLICATE_FRAME_REPLAY", GENERIC_SECURITY_MESSAGE, True, dup, mver)
        if replay := self.store.find_cross_session_replay(session_id, shas, dhashes):
            return self.store.reject(sess, "REPLAY_ATTACK_DETECTED", GENERIC_SECURITY_MESSAGE, True, {"match_type": replay}, mver)

        cont_err, motions, bg_jumps, sims = check_motion_and_continuity(
            expected, POSE_CHALLENGES, n_img, n_crop, n_box, s_imgs, s_crops, s_boxes
        )
        if cont_err is not None:
            return self.store.reject(sess, cont_err[0], GENERIC_SECURITY_MESSAGE, True, cont_err[1], mver)

        occ_fail, occ_rep, step_occ = check_session_occlusions(occlusion_service, n_img, n_box, s_imgs, s_boxes, expected)
        if occ_fail is not None:
            return self.store.reject(sess, occ_fail[0], occ_fail[1], False, occ_fail[2], mver)

        pad_report = pad_service.evaluate_sequence([n_img, *s_imgs], [n_box, *s_boxes]) if pad_service else None
        if pad_report and pad_report["band"] == "SUSPECTED_SPOOF":
            return self.store.reject(sess, "PASSIVE_PAD_SPOOF", GENERIC_SECURITY_MESSAGE, True, {"passive_pad": pad_report}, mver)

        submitted = telemetry.get("steps")
        if not isinstance(submitted, list) or len(submitted) != len(expected):
            return self.store.reject(sess, "CHALLENGE_ORDER_MISMATCH", GENERIC_SECURITY_MESSAGE, True, {"expected": expected}, mver)

        verified_steps = []
        for idx, (code, item) in enumerate(zip(expected, submitted, strict=True)):
            if not isinstance(item, dict) or item.get("code") != code:
                return self.store.reject(sess, "CHALLENGE_ORDER_MISMATCH", GENERIC_SECURITY_MESSAGE, True, {"step_index": idx, "expected": code}, mver)
            if trace_source == "server":
                ok, reason, meta = self.capture_verifier.evaluate(code, item.get("trace", []))
                meta = {k: v for k, v in meta.items() if k != "values"}
            else:
                ok, reason, meta = evaluate_step_trace(code, item.get("trace", []))
            if not ok:
                is_sec = reason in SECURITY_TRACE_REASONS
                msg = f"Could not confirm '{CHALLENGE_CATALOG[code]['short_label']}'. Please follow each prompt clearly."
                return self.store.reject(sess, reason, msg, is_sec, {"step_index": idx, "challenge": code, **meta}, mver)
            if code in POSE_CHALLENGES:
                delta = pose_pixel_delta(n_crop, s_crops[idx])
                meta["pixel_pose_delta"] = round(delta, 2)
                if delta < 3.0:
                    return self.store.reject(sess, "POSE_PIXEL_MISMATCH", GENERIC_SECURITY_MESSAGE, True, {"step_index": idx, "pixel_pose_delta": round(delta, 2)}, mver)
            verified_steps.append({"code": code, "status": "VERIFIED", "trace_source": trace_source, **meta})

        left = self.store.mark_successful(sess, shas, dhashes)
        return build_liveness_result(
            session_id,
            "SUCCESSFUL",
            "STEP_UP_LIVE_VERIFIED",
            "Liveness check passed!",
            mver,
            attempts_remaining=left,
            selfie_sha=shas[0],
            details={
                "challenges_verified": verified_steps,
                "motion_stats": motions,
                "bg_luma_jumps": bg_jumps,
                "appearance_similarity": sims,
                "neutral_selfie_quality": occ_rep["quality"] if occ_rep else None,
                "neutral_selfie_occlusion": occ_rep["probabilities"] if occ_rep else None,
                "step_occlusion": step_occ if occlusion_service else None,
                "passive_pad": pad_report,
            },
        )
