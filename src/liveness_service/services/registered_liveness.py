"""Shared session, challenge, upload and final-result state for the registered capture flow."""
from __future__ import annotations

import hashlib
import json
import logging
import secrets
import time
import uuid
from datetime import datetime, timezone

from redis.exceptions import ConnectionError, TimeoutError, WatchError

from liveness_service.pipelines.liveness.session_store import InMemorySessionStore
from liveness_service.security.idempotency import fingerprint
from liveness_service.services.liveness import CaptureRejected
from liveness_service.storage.capture_store import CaptureNotFound

logger = logging.getLogger(__name__)
FINAL_STATES = {"SUCCESSFUL", "FAILED", "EXPIRED"}
CALLBACK_WINDOW = 24 * 60 * 60


def utc_timestamp(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat().replace("+00:00", "Z")


def redis_text(value: str | bytes) -> str:
    return value.decode() if isinstance(value, bytes) else value


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


class RegisteredLiveness:
    def __init__(self, redis, settings, clock=time.time):
        self.redis = redis
        self.settings = settings
        self.clock = clock
        self.prefix = f"{settings.REDIS_KEY_PREFIX.rstrip(':')}:{{registered}}:"
        self.expirations = self.prefix + "expirations"
        self.outbox = self.prefix + "outbox"
        self.replay_key = self.prefix + "replay"

    def register(self, request) -> dict:
        binding = {
            "kyc_session_id": request.kyc_session_id,
            "liveness_session_id": request.liveness_session_id,
            "expires_at": int(request.expires_at.timestamp()),
        }
        session_key = self.prefix + "session:" + digest(request.token_jti)
        id_key = self.prefix + "id:" + digest(request.liveness_session_id)
        for _ in range(5):
            try:
                with self.redis.pipeline() as tx:
                    tx.watch(session_key, id_key)
                    existing = tx.get(session_key)
                    if existing:
                        state = json.loads(existing)
                        if any(state[name] != value for name, value in binding.items()):
                            raise CaptureRejected(409, "Session registration conflicts with the existing session")
                        return self._registration_result(state)
                    if tx.get(id_key):
                        raise CaptureRejected(409, "Liveness session ID is already registered")
                    now = self.clock()
                    if not now < binding["expires_at"] <= now + self.settings.LIVENESS_SESSION_TTL_SEC:
                        raise CaptureRejected(422, "Token expiry is outside the configured session window")
                    state = {
                        **binding, "status": "PENDING", "attempt_count": 0, "attempts": [],
                        "packages": {}, "frame_sets": [], "challenge": None, "awaiting_step_up": False,
                        "nonce": secrets.token_urlsafe(24),
                    }
                    tx.multi()
                    tx.set(session_key, json.dumps(state))
                    tx.set(id_key, session_key)
                    tx.zadd(self.expirations, {session_key: binding["expires_at"]})
                    tx.execute()
                    return self._registration_result(state)
            except WatchError:
                continue
        raise CaptureRejected(503, "Session registration is busy")

    @staticmethod
    def _registration_result(state: dict) -> dict:
        return {
            "kyc_session_id": state["kyc_session_id"],
            "liveness_session_id": state["liveness_session_id"],
            "expires_at": utc_timestamp(state["expires_at"]),
            "status": state["status"],
            "next_nonce": state["nonce"] if state["status"] == "PENDING" else None,
        }

    def upload(self, service, claims: dict, key: str | None, meta, neutral: bytes | None, steps: list[bytes]) -> dict:
        if not key or key != meta.package_id:
            raise CaptureRejected(422, "Idempotency-Key must match package_id")
        streamed = meta.challenge_id and meta.challenge_evidence and meta.challenge_evidence.step_index is not None
        if not neutral and not streamed:
            raise CaptureRejected(400, "neutral_frame is required")
        neutral_hash = hashlib.sha256(neutral).hexdigest() if neutral else meta.frame_sha256[0]
        actual_hashes = [neutral_hash, *(hashlib.sha256(frame).hexdigest() for frame in steps)]
        if actual_hashes != meta.frame_sha256:
            raise CaptureRejected(400, "Frame integrity validation failed")
        package = meta.model_dump(mode="json")
        if package["challenge_evidence"] is not None and not streamed:
            package["challenge_evidence"].pop("step_index", None)
        request_fingerprint = fingerprint(package)
        legacy_frame_set = fingerprint({"frame_sha256": actual_hashes})
        phase = "passive" if not meta.challenge_id else "step" if streamed else "challenge"
        frame_set = fingerprint({"frame_sha256": actual_hashes, "phase": phase})
        session_key = self.prefix + "session:" + digest(claims["jti"])
        for _ in range(5):
            result = None
            try:
                with self.redis.pipeline() as tx:
                    tx.watch(session_key)
                    raw = tx.get(session_key)
                    if raw is None:
                        raise CaptureRejected(404, "Liveness session is not registered")
                    state = json.loads(raw)
                    self._verify_binding(state, claims, meta.kyc_session_id)
                    if saved := state["packages"].get(key):
                        if saved["fingerprint"] != request_fingerprint:
                            raise CaptureRejected(409, "Idempotency-Key reused with a different upload")
                        return saved["response"]
                    if state["status"] == "EXPIRED" or self.clock() >= state["expires_at"]:
                        raise CaptureRejected(410, "Liveness session expired")
                    if state["status"] in FINAL_STATES:
                        raise CaptureRejected(409, "Liveness session already completed")
                    seen = state["frame_sets"]
                    if frame_set in seen or (legacy_frame_set in seen and (phase != "challenge" or steps)):
                        raise CaptureRejected(409, "Capture frames have already been submitted")
                    self._begin_attempt(state, meta)
                    raw_replay = tx.get(self.replay_key)
                    replay = json.loads(raw_replay or "{}")
                    if not meta.challenge_id and any(
                        saved_sha == actual_hashes[0] for _, saved_sha in replay.get("sha256", [])
                    ):
                        raise CaptureRejected(409, "Capture frames have already been submitted")
                    limit = self.settings.LIVENESS_MAX_ATTEMPTS
                    challenge_limit = limit - state["attempt_count"] + 1
                    challenge_store = InMemorySessionStore(
                        self.settings.LIVENESS_NUM_CHALLENGES, self.settings.LIVENESS_SESSION_TTL_SEC,
                        challenge_limit, deadline=state["expires_at"],
                    )
                    challenge_store.restore(state["challenge"] if meta.challenge_id else None, replay)
                    verifier = service.with_challenge_store(challenge_store)
                    result = verifier.evaluate(meta, neutral, steps)
                    if self.clock() >= state["expires_at"]:
                        raise CaptureRejected(410, "Liveness session expired")
                    challenge_id = meta.challenge_id or (result.get("step_up_session") or {}).get("session_id")
                    state["challenge"], next_replay = challenge_store.snapshot(challenge_id)
                    result["liveness_session_id"] = state["liveness_session_id"]
                    self._finish_attempt(state, result)
                    if result["status"] == "SUCCESSFUL":
                        tx.watch(self.replay_key)
                        if tx.get(self.replay_key) != raw_replay:
                            continue
                    service.store_result(meta, neutral, result)
                    if result["status"] == "SUCCESSFUL" and not meta.challenge_id:
                        next_replay["sha256"].append((state["liveness_session_id"], actual_hashes[0]))
                        next_replay["sha256"] = next_replay["sha256"][-500:]
                    state["packages"][key] = {"fingerprint": request_fingerprint, "response": result}
                    state["frame_sets"].append(frame_set)
                    tx.multi()
                    if state["status"] in FINAL_STATES:
                        self._finalize(tx, session_key, state, result["reason_code"], result)
                    else:
                        tx.set(session_key, json.dumps(state))
                    if result["status"] == "SUCCESSFUL":
                        tx.set(self.replay_key, json.dumps(next_replay), ex=CALLBACK_WINDOW)
                        capture = {
                            "kyc_session_id": state["kyc_session_id"],
                            "liveness_session_id": state["liveness_session_id"],
                            "sha256": result["capture_sha256"],
                        }
                        tx.set(self._capture_key(result["capture_ref"]), json.dumps(capture),
                               ex=self.settings.CAPTURE_RETENTION_DAYS * 86400)
                    tx.execute()
            except WatchError as exc:
                # A lost connection can mean EXEC committed but its reply never arrived.
                # Only discard a staged image when Redis definitively aborted the transaction.
                uncertain_commit = isinstance(exc.__cause__ or exc.__context__, (ConnectionError, TimeoutError))
                if not uncertain_commit and result and result.get("capture_ref"):
                    service.store.delete(result["capture_ref"])
                continue
            service.record(meta, result)
            return result
        raise CaptureRejected(503, "Liveness session is busy. Retry the same upload")

    @staticmethod
    def _verify_binding(state: dict, claims: dict, kyc_session_id: str) -> None:
        signed_session_id = claims.get("liveness_session_id", state["liveness_session_id"])
        if (state["kyc_session_id"] != kyc_session_id or claims["kyc_session_id"] != kyc_session_id
                or state["expires_at"] != claims["exp"] or state["liveness_session_id"] != signed_session_id):
            raise CaptureRejected(403, "Upload does not match the registered liveness session")

    def _begin_attempt(self, state: dict, meta) -> None:
        if meta.challenge_id:
            challenge = state["challenge"]
            if (not challenge or challenge["session_id"] != meta.challenge_id
                    or challenge["nonce"] != meta.challenge_nonce or challenge["nonce_consumed"]
                    or challenge["capture_sha256"] != meta.frame_sha256[0]):
                raise CaptureRejected(409, "Invalid step-up challenge, nonce or capture binding")
            if state["awaiting_step_up"]:
                return
        elif state["awaiting_step_up"] or state["nonce"] != meta.attempt_nonce or not meta.attempt_nonce:
            raise CaptureRejected(409, "Invalid attempt nonce or a step-up challenge is pending")
        if state["attempt_count"] >= self.settings.LIVENESS_MAX_ATTEMPTS:
            raise CaptureRejected(409, "Liveness attempt limit reached")
        state["attempt_count"] += 1
        state["nonce"] = None

    def _finish_attempt(self, state: dict, result: dict) -> None:
        status = result["status"]
        remaining = self.settings.LIVENESS_MAX_ATTEMPTS - state["attempt_count"]
        if status in {"RECAPTURE", "RETRY_ALLOWED"} and remaining == 0:
            result.update(status="FAILED", can_retry=False, next_nonce=None)
            status = "FAILED"
        state["status"] = status if status in FINAL_STATES else "IN_PROGRESS"
        state["awaiting_step_up"] = status in {"STEP_UP_REQUIRED", "STEP_ACCEPTED", "STEP_RETRY"}
        result["attempts_remaining"] = remaining if status not in FINAL_STATES else 0
        if status in {"RECAPTURE", "RETRY_ALLOWED"}:
            state["nonce"] = secrets.token_urlsafe(24)
            result["can_retry"] = True
            result["attempt_nonce"] = state["nonce"]
            if status == "RECAPTURE":
                result["next_nonce"] = state["nonce"]
        if isinstance(result.get("model_version"), str):
            state["model_version"] = result["model_version"]
        state["attempts"].append({
            "attempt": state["attempt_count"], "stage": result["stage"], "status": status,
            "reason_code": result["reason_code"], "at": utc_timestamp(self.clock()),
        })

    def _finalize(self, tx, session_key: str, state: dict, reason: str, result: dict | None = None) -> None:
        now = self.clock()
        event_id = "evt_" + uuid.uuid4().hex
        capture = None
        if result and result.get("capture_ref"):
            capture = {"capture_ref": result["capture_ref"], "sha256": result["capture_sha256"]}
        body = {
            "event": "liveness.completed", "event_id": event_id,
            "kyc_session_id": state["kyc_session_id"], "liveness_session_id": state["liveness_session_id"],
            "status": state["status"], "reason_code": reason, "attempts_used": state["attempt_count"],
            "attempts": state["attempts"], "capture": capture, "completed_at": utc_timestamp(now),
        }
        if state.get("model_version"):
            body["model_versions"] = {"liveness": state["model_version"]}
        tx.set(session_key, json.dumps(state), ex=CALLBACK_WINDOW)
        tx.expire(self.prefix + "id:" + digest(state["liveness_session_id"]), CALLBACK_WINDOW)
        tx.zrem(self.expirations, session_key)
        tx.set(self.prefix + "event:" + event_id, json.dumps({"body": body, "created_at": now, "tries": 0}))
        tx.zadd(self.outbox, {event_id: now})

    def expire_due(self) -> None:
        for session_key in self.redis.zrangebyscore(self.expirations, "-inf", self.clock(), start=0, num=100):
            try:
                with self.redis.pipeline() as tx:
                    tx.watch(session_key)
                    raw = tx.get(session_key)
                    tx.multi()
                    if raw is None:
                        tx.zrem(self.expirations, session_key)
                    else:
                        state = json.loads(raw)
                        if state["status"] in FINAL_STATES:
                            tx.zrem(self.expirations, session_key)
                        elif self.clock() >= state["expires_at"]:
                            state["status"] = "EXPIRED"
                            self._finalize(tx, session_key, state, "SESSION_EXPIRED")
                    tx.execute()
            except WatchError:
                continue  # A concurrent upload or worker changed the session; recheck on the next poll.

    def _capture_key(self, capture_ref: str) -> str:
        return self.prefix + "capture:" + digest(capture_ref)

    def read_capture(self, capture_store, capture_ref: str) -> tuple[bytes, dict]:
        raw = self.redis.get(self._capture_key(capture_ref))
        if raw is None:
            raise CaptureNotFound("Capture is unavailable")
        metadata = json.loads(raw)
        return capture_store.get(capture_ref, expected_sha256=metadata["sha256"]), metadata
