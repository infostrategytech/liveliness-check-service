"""Expired-session results, the Redis session and idempotency stores, and capture key rotation."""
from __future__ import annotations

import os
import time

import pytest
from cryptography.fernet import Fernet

from liveness_service.pipelines.liveness.evidence import StepEvidence
from liveness_service.pipelines.liveness.session_store import InMemorySessionStore
from liveness_service.security.idempotency import IdempotencyConflict, RedisIdempotencyStore
from liveness_service.security.signing import ResultSigner
from liveness_service.services.session_results import SessionResultReporter
from liveness_service.storage.capture_store import CaptureIntegrityError, LocalCaptureStore

fakeredis = pytest.importorskip("fakeredis")


def _expire(store, sid):
    if isinstance(store, InMemorySessionStore):
        store._sessions[sid].expires_at = time.time() - 1
    else:
        sess = store._load(sid)
        sess.expires_at = time.time() - 1
        store._save(sess)
        store.r.zadd(store._k("expiry"), {sid: sess.expires_at})


@pytest.fixture(params=["memory", "redis"])
def store(request):
    if request.param == "memory":
        return InMemorySessionStore(session_ttl_sec=600, max_attempts=3)
    from liveness_service.pipelines.liveness.redis_session_store import RedisSessionStore

    return RedisSessionStore(fakeredis.FakeRedis(), session_ttl_sec=600, max_attempts=3)


def test_abandoned_session_is_reported_once_as_expired(store):
    sid = store.create()["session_id"]
    finished = store.create()
    done = finished["session_id"]
    store.bind(sid, "kyc_1", "a" * 64)
    sess, _ = store.consume_attempt(done, finished["nonce"], "m")
    store.mark_successful(sess, ["b" * 64], [1])
    _expire(store, sid)
    _expire(store, done)

    claimed = store.claim_expired()
    assert [c["session_id"] for c in claimed] == [sid]
    assert claimed[0]["status"] == "EXPIRED" and claimed[0]["kyc_session_id"] == "kyc_1"
    assert claimed[0]["reason_code"] == "SESSION_EXPIRED" and claimed[0]["attempts_used"] == 0
    assert store.claim_expired() == []
    assert store.session_result(sid)["status"] == "EXPIRED"
    assert store.session_result(done)["status"] == "SUCCESSFUL"


def test_reporter_signs_and_retries_callbacks(store):
    signer = ResultSigner("ES256", "t", private_pem=ResultSigner.generate_dev_key())
    calls, codes = [], [500, 200]

    def sender(url, body, headers):
        calls.append((url, body, headers))
        return codes.pop(0)

    rep = SessionResultReporter(store, signer, "https://backend/cb", "cb-key", sender=sender)
    sid = store.create()["session_id"]
    _expire(store, sid)
    assert rep.sweep_once() == 0  # first delivery fails, stays queued
    rep._outbox[0]["next_at"] = 0
    assert rep.sweep_once() == 1
    url, body, headers = calls[-1]
    assert body["status"] == "EXPIRED" and headers["X-Service-Key"] == "cb-key"
    assert headers["Idempotency-Key"] == f"{sid}:EXPIRED"
    assert signer.verify(body["signature"])["session_id"] == sid
    assert rep.sweep_once() == 0 and len(calls) == 2


def test_redis_store_survives_a_restart_and_shares_replay_state():
    from liveness_service.pipelines.liveness.redis_session_store import RedisSessionStore

    server = fakeredis.FakeServer()
    a = RedisSessionStore(fakeredis.FakeRedis(server=server))
    b = RedisSessionStore(fakeredis.FakeRedis(server=server))  # another replica, or the same one after a restart
    created = a.create()
    sid, nonce = created["session_id"], created["nonce"]
    assert a.bind(sid, "kyc_1", "n" * 64) and not b.bind(sid, "kyc_2", "x" * 64)
    assert b.check_open(sid, nonce, ("kyc_1", "n" * 64)) is None
    b.put_step(sid, 0, StepEvidence(b"\xff\xd8jpeg", {"x": 1.0}, [{"t": 0}], {"peak": 0.5}))
    step = a.cached_steps(sid)[0]
    assert step.frame == b"\xff\xd8jpeg" and step.diagnostics == {"peak": 0.5}

    sess, err = b.consume_attempt(sid, nonce, "m", binding=("kyc_1", "n" * 64))
    assert err is None and sess.attempts == 1
    _, err = a.consume_attempt(sid, nonce, "m", binding=("kyc_1", "n" * 64))
    assert err["reason_code"] == "NONCE_REPLAYED"
    retry = a.reject(sess, "CHALLENGE_TIMEOUT", "Try again", False, {}, "m")
    assert retry["status"] == "RETRY_ALLOWED" and b.check_open(sid, retry["next_nonce"], ("kyc_1", "n" * 64)) is None

    sess, _ = b.consume_attempt(sid, retry["next_nonce"], "m", binding=("kyc_1", "n" * 64))
    b.mark_successful(sess, ["s" * 64], [0b1011])
    other = a.create()["session_id"]
    assert a.find_cross_session_replay(other, ["s" * 64], [0]) == "exact_sha256"
    assert a.session_result(sid)["status"] == "SUCCESSFUL"


def test_redis_idempotency_is_shared():
    server = fakeredis.FakeServer()
    one = RedisIdempotencyStore(fakeredis.FakeRedis(server=server), 60)
    two = RedisIdempotencyStore(fakeredis.FakeRedis(server=server), 60)
    one.put("k", "fp1", {"ok": True})
    assert two.get("k", "fp1") == {"ok": True}
    with pytest.raises(IdempotencyConflict):
        two.get("k", "fp2")


def test_capture_key_rotation(tmp_path):
    old, new = Fernet.generate_key().decode(), Fernet.generate_key().decode()
    ref = LocalCaptureStore(tmp_path, old).put("cap_abcdef", b"selfie")
    path = tmp_path / "cap_abcdef.bin"
    os.utime(path, (1_000_000, 1_000_000))

    rotating = LocalCaptureStore(tmp_path, f"{new},{old}")
    assert rotating.get(ref) == b"selfie"  # old captures still readable during rotation
    assert rotating.rotate_keys() == 1
    assert LocalCaptureStore(tmp_path, new).get(ref) == b"selfie"
    assert rotating.stored_at(ref) == 1_000_000  # retention clock unchanged
    with pytest.raises(CaptureIntegrityError):
        LocalCaptureStore(tmp_path, old).get(ref)
    assert rotating.purge(retention_sec=86400) == 1 and not path.exists()
