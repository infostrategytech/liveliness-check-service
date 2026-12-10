"""Redis-backed challenge session store, shared by every worker and replica.

Same methods as InMemorySessionStore, so an instance can restart or a request can land on another replica in the
middle of a session without the user starting again. Each session is one JSON document; changes to it run under a
short per-session lock. Used nonces, replay fingerprints and expiry reporting are shared the same way.
"""
from __future__ import annotations

import base64
import json
import secrets
import time
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from liveness_service.core.types import ChallengeSession
from liveness_service.pipelines.liveness.catalog import (
    CHALLENGE_CATALOG,
    GENERIC_SECURITY_MESSAGE,
    pick_random_challenges,
)
from liveness_service.pipelines.liveness.integrity import hamming_distance
from liveness_service.pipelines.liveness.session_store import build_liveness_result, session_view

MAX_STEP_FAILURES = 6
RECENT_FINGERPRINTS = 500


def _json_default(o: Any) -> Any:
    if hasattr(o, "item"):  # numpy scalars in diagnostics
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"Not JSON serialisable: {type(o).__name__}")


def _dump_step(step: Any) -> Dict[str, Any]:
    return {"frame": base64.b64encode(step.frame).decode(), "box": step.box, "trace": step.trace,
            "diagnostics": step.diagnostics}


def _load_step(raw: Dict[str, Any]) -> Any:
    from liveness_service.pipelines.liveness.evidence import StepEvidence

    return StepEvidence(base64.b64decode(raw["frame"]), raw["box"], raw["trace"], raw["diagnostics"])


def dump_session(sess: ChallengeSession) -> str:
    data = asdict(sess)
    data["steps"] = {str(i): _dump_step(s) for i, s in sess.steps.items()}
    return json.dumps(data, default=_json_default, separators=(",", ":"))


def load_session(raw: str | bytes) -> ChallengeSession:
    data = json.loads(raw)
    steps = data.pop("steps", {}) or {}
    sess = ChallengeSession(**data)
    sess.steps = {int(i): _load_step(s) for i, s in steps.items()}
    return sess


class RedisSessionStore:
    MAX_STEP_FAILURES = MAX_STEP_FAILURES

    def __init__(self, client, num_challenges: int = 3, session_ttl_sec: int = 600, max_attempts: int = 3,
                 retain_sec: int = 3600, prefix: str = "liveness:", lock_timeout_sec: float = 10.0):
        self.r = client
        self.num_challenges = max(1, min(num_challenges, len(CHALLENGE_CATALOG)))
        self.session_ttl_sec = session_ttl_sec
        self.max_attempts = max_attempts
        self.retain_sec = retain_sec
        self.p = prefix
        self.lock_timeout_sec = lock_timeout_sec
        self._rng = secrets.SystemRandom()

    @classmethod
    def from_url(cls, url: str, **kwargs) -> "RedisSessionStore":
        import redis

        return cls(redis.Redis.from_url(url), **kwargs)

    # Keys and storage
    def _k(self, *parts: str) -> str:
        return self.p + ":".join(parts)

    def _load(self, session_id: str) -> Optional[ChallengeSession]:
        raw = self.r.get(self._k("sess", session_id))
        return load_session(raw) if raw else None

    def _save(self, sess: ChallengeSession) -> None:
        ttl = max(1, int(sess.expires_at - time.time() + self.retain_sec))
        self.r.set(self._k("sess", sess.session_id), dump_session(sess), ex=ttl)

    def _lock(self, session_id: str):
        return self.r.lock(self._k("lock", session_id), timeout=self.lock_timeout_sec,
                           blocking_timeout=self.lock_timeout_sec)

    def _update(self, session_id: str, fn: Callable[[ChallengeSession], Any]) -> Tuple[Optional[ChallengeSession], Any]:
        """Load, change and save one session under its lock. fn returns a value; returning False skips the save."""
        with self._lock(session_id):
            sess = self._load(session_id)
            if sess is None:
                return None, None
            out = fn(sess)
            if out is not False:
                self._save(sess)
            return sess, out

    # Session lifecycle
    def create(self, num_challenges: Optional[int] = None) -> Dict[str, Any]:
        now = time.time()
        count = self.num_challenges if num_challenges is None else int(num_challenges)
        chosen = pick_random_challenges(count, rng=self._rng)
        sess = ChallengeSession(
            session_id="liv_" + secrets.token_hex(12),
            nonce=secrets.token_urlsafe(24),
            challenges=chosen,
            created_at=now,
            expires_at=now + self.session_ttl_sec,
            max_attempts=self.max_attempts,
        )
        self._save(sess)
        self.r.zadd(self._k("expiry"), {sess.session_id: sess.expires_at})
        return {
            "session_id": sess.session_id,
            "nonce": sess.nonce,
            "status": sess.status,
            "expires_in_sec": self.session_ttl_sec,
            "expires_at": round(sess.expires_at, 3),
            "max_attempts": sess.max_attempts,
            "challenges": [dict(CHALLENGE_CATALOG[c]) for c in chosen],
        }

    def bind(self, session_id: str, kyc_session_id: str, capture_sha256: str) -> bool:
        def fn(sess: ChallengeSession):
            if sess.kyc_session_id is not None:
                return False
            sess.kyc_session_id, sess.capture_sha256 = kyc_session_id, capture_sha256
            return True

        _, out = self._update(session_id, fn)
        return bool(out)

    def challenges_for(self, session_id: str) -> Optional[List[str]]:
        sess = self._load(session_id)
        return list(sess.challenges) if sess else None

    def check_open(self, session_id: str, nonce: str, binding: Tuple[str, str]) -> Optional[str]:
        sess = self._load(session_id)
        if sess is None:
            return "INVALID_SESSION"
        if sess.kyc_session_id is not None and tuple(binding) != (sess.kyc_session_id, sess.capture_sha256):
            return "SESSION_BINDING_MISMATCH"
        if time.time() > sess.expires_at:
            return "SESSION_EXPIRED"
        if sess.status != "IN_PROGRESS" or sess.nonce_consumed or nonce != sess.nonce:
            return "NONCE_REPLAYED"
        if sess.step_failures >= self.MAX_STEP_FAILURES:
            return "ATTEMPTS_EXCEEDED"
        return None

    def put_step(self, session_id: str, idx: int, evidence: Any) -> None:
        self._update(session_id, lambda s: s.steps.__setitem__(idx, evidence))

    def step_failed(self, session_id: str) -> int:
        def fn(sess: ChallengeSession):
            sess.step_failures += 1
            return max(0, self.MAX_STEP_FAILURES - sess.step_failures)

        _, left = self._update(session_id, fn)
        return left or 0

    def cached_steps(self, session_id: str) -> Dict[int, Any]:
        sess = self._load(session_id)
        return dict(sess.steps) if sess else {}

    def consume_attempt(self, session_id: str, nonce: str, mver: str,
                        binding: Optional[Tuple[str, str]] = None) -> Tuple[Optional[ChallengeSession], Optional[Dict[str, Any]]]:
        now = time.time()

        def fn(sess: ChallengeSession):
            if sess.kyc_session_id is not None and (tuple(binding) if binding else None) != (sess.kyc_session_id, sess.capture_sha256):
                return False, build_liveness_result(session_id, "FAILED", "SESSION_BINDING_MISMATCH", GENERIC_SECURITY_MESSAGE, mver)
            if now > sess.expires_at:
                sess.status = "EXPIRED"
                return True, build_liveness_result(session_id, "EXPIRED", "SESSION_EXPIRED", "Your verification session expired. Please start again.", mver)
            if sess.status == "SUCCESSFUL":
                return False, build_liveness_result(session_id, "FAILED", "SESSION_ALREADY_COMPLETED", GENERIC_SECURITY_MESSAGE, mver)
            if sess.attempts >= sess.max_attempts:
                sess.status = "FAILED"
                return True, build_liveness_result(session_id, "FAILED", "ATTEMPTS_EXCEEDED", "Too many unsuccessful attempts. Please start a new session.", mver)
            if not nonce or nonce != sess.nonce or sess.nonce_consumed or self.r.exists(self._k("nonce", nonce)):
                return False, build_liveness_result(session_id, "FAILED", "NONCE_REPLAYED", GENERIC_SECURITY_MESSAGE, mver)
            sess.nonce_consumed = True
            sess.attempts += 1
            self.r.set(self._k("nonce", nonce), 1, ex=self.session_ttl_sec + self.retain_sec)
            return True, None

        with self._lock(session_id):
            sess = self._load(session_id)
            if sess is None:
                return None, build_liveness_result(session_id, "FAILED", "INVALID_SESSION", GENERIC_SECURITY_MESSAGE, mver)
            save, err = fn(sess)
            if save:
                self._save(sess)
            return (None, err) if err else (sess, None)

    def reject(self, sess: ChallengeSession, reason: str, user_msg: str, is_sec: bool, details: Dict[str, Any], mver: str) -> Dict[str, Any]:
        def fn(cur: ChallengeSession):
            left = max(0, cur.max_attempts - cur.attempts)
            can_retry = left > 0 and time.time() < cur.expires_at and reason not in ("REPLAY_ATTACK_DETECTED", "DUPLICATE_FRAME_REPLAY")
            next_nonce = secrets.token_urlsafe(24) if can_retry else None
            if can_retry:
                cur.nonce, cur.nonce_consumed, cur.status = next_nonce, False, "IN_PROGRESS"
            else:
                cur.status = "FAILED"
            cur.last_reason_code = reason
            return left, can_retry, next_nonce

        cur, out = self._update(sess.session_id, fn)
        if cur is None:  # gone from Redis between consume and reject: treat as final
            left, can_retry, next_nonce = 0, False, None
        else:
            left, can_retry, next_nonce = out
            sess.nonce, sess.nonce_consumed, sess.status, sess.last_reason_code = (
                cur.nonce, cur.nonce_consumed, cur.status, cur.last_reason_code)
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

    # Replay detection across sessions, shared by every replica
    def find_cross_session_replay(self, session_id: str, shas: Sequence[str], dhashes: Sequence[int]) -> Optional[str]:
        recent_sha = [x.decode() if isinstance(x, bytes) else x for x in self.r.lrange(self._k("recent", "sha"), 0, -1)]
        recent_dh = [x.decode() if isinstance(x, bytes) else x for x in self.r.lrange(self._k("recent", "dhash"), 0, -1)]
        sha_pairs = [e.split("|", 1) for e in recent_sha]
        dh_pairs = [(sid, int(h)) for sid, h in (e.split("|", 1) for e in recent_dh)]
        for sha, dh in zip(shas, dhashes, strict=True):
            if any(sid != session_id and s == sha for sid, s in sha_pairs):
                return "exact_sha256"
            if any(sid != session_id and hamming_distance(h, dh) <= 2 for sid, h in dh_pairs):
                return "perceptual_dhash"
        return None

    def mark_successful(self, sess: ChallengeSession, shas: Sequence[str], dhashes: Sequence[int]) -> int:
        def fn(cur: ChallengeSession):
            cur.status = "SUCCESSFUL"
            cur.verified_selfie_sha256 = shas[0]
            cur.last_reason_code = "STEP_UP_LIVE_VERIFIED"
            return max(0, cur.max_attempts - cur.attempts)

        _, left = self._update(sess.session_id, fn)
        sess.status, sess.verified_selfie_sha256, sess.last_reason_code = "SUCCESSFUL", shas[0], "STEP_UP_LIVE_VERIFIED"
        pipe = self.r.pipeline()
        for sha, dh in zip(shas, dhashes, strict=True):
            pipe.lpush(self._k("recent", "sha"), f"{sess.session_id}|{sha}")
            pipe.lpush(self._k("recent", "dhash"), f"{sess.session_id}|{int(dh)}")
        pipe.ltrim(self._k("recent", "sha"), 0, RECENT_FINGERPRINTS - 1)
        pipe.ltrim(self._k("recent", "dhash"), 0, RECENT_FINGERPRINTS - 1)
        pipe.execute()
        return left or 0

    # Final results for Backend
    def session_result(self, session_id: str) -> Optional[Dict[str, Any]]:
        sess = self._load(session_id)
        return session_view(sess) if sess else None

    def claim_expired(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Each expired session is claimed by exactly one replica (SET NX), so Backend gets one EXPIRED result."""
        now = time.time()
        out: List[Dict[str, Any]] = []
        for raw in self.r.zrangebyscore(self._k("expiry"), 0, now, start=0, num=limit):
            sid = raw.decode() if isinstance(raw, bytes) else raw
            self.r.zrem(self._k("expiry"), sid)
            if not self.r.set(self._k("reported", sid), 1, nx=True, ex=self.retain_sec):
                continue

            def fn(sess: ChallengeSession):
                if sess.status in ("SUCCESSFUL", "FAILED"):
                    return False
                sess.status = "EXPIRED"
                return True

            sess, expired = self._update(sid, fn)
            if sess is not None and expired:
                out.append(session_view(sess, now))
        return out
