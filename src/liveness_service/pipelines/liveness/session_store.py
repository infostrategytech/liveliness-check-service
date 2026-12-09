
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


class InMemorySessionStore:
    """Process-local session store. Swap for a Redis-backed store with the same methods for multiple workers."""


    def __init__(self, num_challenges: int = 3, session_ttl_sec: int = 600, max_attempts: int = 3):
        self.num_challenges = max(1, min(num_challenges, len(CHALLENGE_CATALOG)))
        self.session_ttl_sec = session_ttl_sec
        self.max_attempts = max_attempts
        self._lock = threading.RLock()
        self._rng = secrets.SystemRandom()
        self._sessions: Dict[str, ChallengeSession] = {}
        self._used_nonces: Deque[str] = deque(maxlen=2000)
        self._recent_dhashes: Deque[Tuple[str, int]] = deque(maxlen=500)
        self._recent_sha256: Deque[Tuple[str, str]] = deque(maxlen=500)

    def create(self, num_challenges: Optional[int] = None, *, local_smile_only: bool = False) -> Dict[str, Any]:
        now = time.time()
        count = self.num_challenges if num_challenges is None else int(num_challenges)
        chosen = ["SMILE"] if local_smile_only else pick_random_challenges(count, rng=self._rng)
        sess = ChallengeSession(
            session_id="liv_" + secrets.token_hex(12),
            nonce=secrets.token_urlsafe(24),
            challenges=chosen,
            created_at=now,
            expires_at=now + self.session_ttl_sec,
            max_attempts=self.max_attempts,
        )
        with self._lock:
            for sid in [k for k, v in self._sessions.items() if now > v.expires_at + 300]:
                del self._sessions[sid]
            self._sessions[sess.session_id] = sess
        return {
            "session_id": sess.session_id,
            "nonce": sess.nonce,
            "status": sess.status,
            "expires_in_sec": self.session_ttl_sec,
            "expires_at": round(sess.expires_at, 3),
            "max_attempts": sess.max_attempts,
            "challenges": [dict(CHALLENGE_CATALOG[c]) for c in chosen],
        }

    def bind_capture(self, session_id, kyc_session_id, neutral_hash):
        with self._lock:
            sess = self._sessions[session_id]
            sess.capture_binding = (kyc_session_id, neutral_hash)

    def capture_challenges(self, session_id, nonce, kyc_session_id, neutral_hash):
        with self._lock:
            sess = self._sessions.get(session_id)
            if (sess is None or time.time() > sess.expires_at or sess.nonce != nonce
                or sess.nonce_consumed or sess.status != 'IN_PROGRESS'
                or getattr(sess, 'capture_binding', None) != (kyc_session_id, neutral_hash)):
                return None
            return list(sess.challenges)

    def consume_attempt(self, session_id: str, nonce: str, mver: str) -> Tuple[Optional[ChallengeSession], Optional[Dict[str, Any]]]:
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
            if sess.status == "FAILED":
                return None, build_liveness_result(session_id, "FAILED", "SESSION_FAILED", GENERIC_SECURITY_MESSAGE, mver)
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
            can_retry = not is_sec and left > 0 and time.time() < sess.expires_at and reason not in ("REPLAY_ATTACK_DETECTED", "DUPLICATE_FRAME_REPLAY")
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
