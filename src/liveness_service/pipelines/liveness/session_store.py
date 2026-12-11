
from __future__ import annotations

import secrets
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from liveness_service.core.types import ChallengeSession
from liveness_service.pipelines.liveness.catalog import (
    CHALLENGE_CATALOG,
    GENERIC_SECURITY_MESSAGE,
    pick_random_challenges,
)
from liveness_service.pipelines.liveness.integrity import hamming_distance


def build_liveness_result(
    session_id: str,
    status: str,
    reason_code: str,
    user_message: str,
    model_version: str,
    can_retry: bool = False,
    next_nonce: Optional[str] = None,
    attempts_remaining: int = 0,
    selfie_sha: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "session_id": session_id,
        "status": status,
        "reason_code": reason_code,
        "user_message": user_message,
        "can_retry": can_retry,
        "next_nonce": next_nonce,
        "attempts_remaining": attempts_remaining,
        "verified_selfie_sha256": selfie_sha,
        "details": details or {},
        "model_version": model_version,
    }


FINAL_STATUSES = ("SUCCESSFUL", "FAILED", "EXPIRED")


def session_view(sess: ChallengeSession, now: Optional[float] = None) -> Dict[str, Any]:
    """Backend-facing state of a session. A session past its expiry that never finished reads as EXPIRED."""
    now = time.time() if now is None else now
    status = sess.status
    if status not in ("SUCCESSFUL", "FAILED") and now > sess.expires_at:
        status = "EXPIRED"
    return {
        "session_id": sess.session_id,
        "kyc_session_id": sess.kyc_session_id,
        "status": status,
        "reason_code": "SESSION_EXPIRED" if status == "EXPIRED" else sess.last_reason_code,
        "attempts_used": sess.attempts,
        "max_attempts": sess.max_attempts,
        "created_at": round(sess.created_at, 3),
        "expires_at": round(sess.expires_at, 3),
        "verified_selfie_sha256": sess.verified_selfie_sha256,
    }


class InMemorySessionStore:
    """Process-local session store, for development and a single worker. RedisSessionStore has the same methods
    and is what runs with more than one worker or replica."""

    def __init__(self, num_challenges: int = 3, session_ttl_sec: int = 600, max_attempts: int = 3,
                 retain_sec: int = 3600, deadline: Optional[float] = None):
        self.num_challenges = max(1, min(num_challenges, len(CHALLENGE_CATALOG)))
        self.session_ttl_sec = session_ttl_sec
        self.max_attempts = max_attempts
        self.deadline = deadline
        self.retain_sec = retain_sec  # how long a finished or expired session stays readable after expiry
        self.deadline = deadline
        self._reported: set = set()
        self._lock = threading.RLock()
        self._rng = secrets.SystemRandom()
        self._sessions: Dict[str, ChallengeSession] = {}
        self._used_nonces: Deque[str] = deque(maxlen=2000)
        self._recent_dhashes: Deque[Tuple[str, int]] = deque(maxlen=500)
        self._recent_sha256: Deque[Tuple[str, str]] = deque(maxlen=500)

    def create(self, num_challenges: Optional[int] = None) -> Dict[str, Any]:
        now = time.time()
        count = self.num_challenges if num_challenges is None else int(num_challenges)
        chosen = pick_random_challenges(count, rng=self._rng)
        expires_at = now + self.session_ttl_sec
        if self.deadline is not None:
            expires_at = min(expires_at, self.deadline)
        sess = ChallengeSession(
            session_id="liv_" + secrets.token_hex(12),
            nonce=secrets.token_urlsafe(24),
            challenges=chosen,
            created_at=now,
            expires_at=expires_at,
            max_attempts=self.max_attempts,
        )
        with self._lock:
            for sid in [k for k, v in self._sessions.items() if now > v.expires_at + self.retain_sec]:
                del self._sessions[sid]
                self._reported.discard(sid)
            self._sessions[sess.session_id] = sess
        return {
            "session_id": sess.session_id,
            "nonce": sess.nonce,
            "status": sess.status,
            "expires_in_sec": max(0, round(sess.expires_at - now)),
            "expires_at": round(sess.expires_at, 3),
            "max_attempts": sess.max_attempts,
            "challenges": [dict(CHALLENGE_CATALOG[c]) for c in chosen],
        }

    def restore(self, challenge: dict | None, replay: dict) -> None:
        """Load challenge and replay state into a fresh, request-local verifier."""
        if challenge is not None:
            import json

            from liveness_service.pipelines.liveness.redis_session_store import load_session

            session = load_session(json.dumps(challenge))
            self._sessions[session.session_id] = session
        self._recent_sha256.extend(tuple(pair) for pair in replay.get("sha256", []))
        self._recent_dhashes.extend(tuple(pair) for pair in replay.get("dhash", []))

    def snapshot(self, session_id: str | None) -> tuple[dict | None, dict]:
        session = self._sessions.get(session_id) if session_id else None
        import json

        from liveness_service.pipelines.liveness.redis_session_store import dump_session

        return (json.loads(dump_session(session)) if session else None,
                {"sha256": list(self._recent_sha256), "dhash": list(self._recent_dhashes)})

    def bind(self, session_id: str, kyc_session_id: str, capture_sha256: str) -> bool:
        """Tie a session to the KYC session and neutral frame it was issued for. Binding happens once."""
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None or sess.kyc_session_id is not None:
                return False
            sess.kyc_session_id, sess.capture_sha256 = kyc_session_id, capture_sha256
            return True

    def challenges_for(self, session_id: str) -> Optional[List[str]]:
        with self._lock:
            sess = self._sessions.get(session_id)
            return list(sess.challenges) if sess else None

    MAX_STEP_FAILURES = 6

    def check_open(self, session_id: str, nonce: str, binding: Tuple[str, str]) -> Optional[str]:
        """Read-only check for a streamed step upload: open, unexpired, bound to this KYC session and neutral frame,
        current nonce. Returns a reason code when the step must be refused, None when it may be measured."""
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                return "INVALID_SESSION"
            if sess.kyc_session_id is not None and binding != (sess.kyc_session_id, sess.capture_sha256):
                return "SESSION_BINDING_MISMATCH"
            if time.time() > sess.expires_at:
                return "SESSION_EXPIRED"
            if sess.status != "IN_PROGRESS" or sess.nonce_consumed or nonce != sess.nonce:
                return "NONCE_REPLAYED"
            if sess.step_failures >= self.MAX_STEP_FAILURES:
                return "ATTEMPTS_EXCEEDED"
            return None

    def put_step(self, session_id: str, idx: int, evidence: Any) -> None:
        with self._lock:
            if session_id in self._sessions:
                self._sessions[session_id].steps[idx] = evidence

    def step_failed(self, session_id: str) -> int:
        """Count a failed streamed step; returns how many step retries are left."""
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                return 0
            sess.step_failures += 1
            return max(0, self.MAX_STEP_FAILURES - sess.step_failures)

    def cached_steps(self, session_id: str) -> Dict[int, Any]:
        with self._lock:
            sess = self._sessions.get(session_id)
            return dict(sess.steps) if sess else {}

    def consume_attempt(self, session_id: str, nonce: str, mver: str,
                        binding: Optional[Tuple[str, str]] = None) -> Tuple[Optional[ChallengeSession], Optional[Dict[str, Any]]]:
        """binding=(kyc_session_id, neutral sha256). A bound session only accepts packages that match it."""
        now = time.time()
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                return None, build_liveness_result(session_id, "FAILED", "INVALID_SESSION", GENERIC_SECURITY_MESSAGE, mver)
            if sess.kyc_session_id is not None and binding != (sess.kyc_session_id, sess.capture_sha256):
                return None, build_liveness_result(session_id, "FAILED", "SESSION_BINDING_MISMATCH", GENERIC_SECURITY_MESSAGE, mver)
            if now > sess.expires_at:
                sess.status = "EXPIRED"
                return None, build_liveness_result(session_id, "EXPIRED", "SESSION_EXPIRED", "Your verification session expired. Please start again.", mver)
            if sess.status == "SUCCESSFUL":
                return None, build_liveness_result(session_id, "FAILED", "SESSION_ALREADY_COMPLETED", GENERIC_SECURITY_MESSAGE, mver)
            if sess.attempts >= sess.max_attempts:
                sess.status = "FAILED"
                return None, build_liveness_result(session_id, "FAILED", "ATTEMPTS_EXCEEDED", "Too many unsuccessful attempts. Please start a new session.", mver)
            if not nonce or nonce != sess.nonce or sess.nonce_consumed or nonce in self._used_nonces:
                return None, build_liveness_result(session_id, "FAILED", "NONCE_REPLAYED", GENERIC_SECURITY_MESSAGE, mver)
            sess.nonce_consumed = True
            sess.attempts += 1
            self._used_nonces.append(nonce)
            return sess, None

    def reject(self, sess: ChallengeSession, reason: str, user_msg: str, is_sec: bool, details: Dict[str, Any], mver: str) -> Dict[str, Any]:
        with self._lock:
            left = max(0, sess.max_attempts - sess.attempts)
            can_retry = left > 0 and time.time() < sess.expires_at and reason not in ("REPLAY_ATTACK_DETECTED", "DUPLICATE_FRAME_REPLAY")
            next_nonce = secrets.token_urlsafe(24) if can_retry else None
            if can_retry:
                sess.nonce, sess.nonce_consumed, sess.status = next_nonce, False, "IN_PROGRESS"
            else:
                sess.status = "FAILED"
            sess.last_reason_code = reason
        return build_liveness_result(
            sess.session_id,
            "RETRY_ALLOWED" if can_retry else "FAILED",
            reason,
            GENERIC_SECURITY_MESSAGE if is_sec else user_msg,
            mver,
            can_retry=can_retry,
            next_nonce=next_nonce,
            attempts_remaining=left if can_retry else 0,
            details=details,
        )

    def find_cross_session_replay(self, session_id: str, shas: Sequence[str], dhashes: Sequence[int]) -> Optional[str]:
        with self._lock:
            for sha, dh in zip(shas, dhashes, strict=True):
                if any(sid != session_id and s == sha for sid, s in self._recent_sha256):
                    return "exact_sha256"
                if any(sid != session_id and hamming_distance(h, dh) <= 2 for sid, h in self._recent_dhashes):
                    return "perceptual_dhash"
        return None

    def mark_successful(self, sess: ChallengeSession, shas: Sequence[str], dhashes: Sequence[int]) -> int:
        with self._lock:
            sess.status = "SUCCESSFUL"
            sess.verified_selfie_sha256 = shas[0]
            sess.last_reason_code = "STEP_UP_LIVE_VERIFIED"
            for sha, dh in zip(shas, dhashes, strict=True):
                self._recent_sha256.append((sess.session_id, sha))
                self._recent_dhashes.append((sess.session_id, dh))
            return max(0, sess.max_attempts - sess.attempts)

    def session_result(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            sess = self._sessions.get(session_id)
            return session_view(sess) if sess else None

    def claim_expired(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Mark sessions that ran out without finishing as EXPIRED and return each one once, for the final
        result Backend gets on abandoned sessions."""
        now = time.time()
        out: List[Dict[str, Any]] = []
        with self._lock:
            for sess in self._sessions.values():
                if len(out) >= limit:
                    break
                if (sess.session_id in self._reported or now <= sess.expires_at
                        or sess.status in ("SUCCESSFUL", "FAILED")):
                    continue
                sess.status = "EXPIRED"
                self._reported.add(sess.session_id)
                out.append(session_view(sess, now))
        return out
