import hashlib

import jwt
import pytest
from cryptography.fernet import Fernet

from liveness_service.security import (
    AuthError,
    IdempotencyConflict,
    InMemoryIdempotencyStore,
    ResultSigner,
    ServiceKeyAuthenticator,
)
from liveness_service.storage import CaptureIntegrityError, CaptureNotFound, LocalCaptureStore


def test_capture_store_encrypts_and_checks_hash(tmp_path):
    store = LocalCaptureStore(tmp_path, Fernet.generate_key().decode())
    ref = store.put("liv_000001", b"jpeg-bytes")
    assert b"jpeg-bytes" not in (tmp_path / "liv_000001.bin").read_bytes()
    assert store.get(ref, hashlib.sha256(b"jpeg-bytes").hexdigest()) == b"jpeg-bytes"
    with pytest.raises(CaptureIntegrityError):
        store.get(ref, "0" * 64)
    with pytest.raises(CaptureNotFound):
        store.get("local://liv_999999")
    with pytest.raises(ValueError):
        store.put("../../etc", b"x")


def test_authenticator():
    auth = ServiceKeyAuthenticator(["old", "new"])
    auth.verify("new")
    with pytest.raises(AuthError) as e:
        auth.verify("bad")
    assert e.value.status_code == 401
    with pytest.raises(AuthError) as e:
        ServiceKeyAuthenticator([]).verify("x")
    assert e.value.status_code == 503
    ServiceKeyAuthenticator([], allow_unauthenticated=True).verify(None)


def test_signer_round_trip():
    signer = ResultSigner("ES256", "k1", private_pem=ResultSigner.generate_dev_key())
    token = signer.sign({"score": 0.5})
    public = jwt.algorithms.ECAlgorithm.from_jwk(signer.jwks()["keys"][0])
    assert jwt.decode(token, public, algorithms=["ES256"])["result"] == {"score": 0.5}


def test_idempotency_replay_and_conflict():
    store = InMemoryIdempotencyStore(ttl_sec=60)
    store.put("k", "fp1", {"r": 1})
    assert store.get("k", "fp1") == {"r": 1}
    with pytest.raises(IdempotencyConflict):
        store.get("k", "fp2")
