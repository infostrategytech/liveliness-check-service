"""AWS deployment adapters: S3 capture store, stdout logs, signing key from an environment variable."""
from __future__ import annotations

import json
import time

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from liveness_service.monitoring.prediction_log import PredictionLogger
from liveness_service.security.signing import ResultSigner, build_signer
from liveness_service.storage.capture_store import CaptureIntegrityError, CaptureNotFound, S3CaptureStore

moto = pytest.importorskip("moto")
boto3 = pytest.importorskip("boto3")

BUCKET = "irecharge-ai-lab-liveness-captures-stg"


@pytest.fixture
def s3(monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "af-south-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    with moto.mock_aws():
        client = boto3.client("s3", region_name="af-south-1")
        client.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": "af-south-1"})
        yield client


def test_s3_store_round_trip_and_rotation(s3):
    old, new = Fernet.generate_key().decode(), Fernet.generate_key().decode()
    store = S3CaptureStore(BUCKET, old, client=s3)
    ref = store.put("cap_abcdef", b"selfie")
    assert ref == f"s3://{BUCKET}/captures/cap_abcdef.bin"
    raw = s3.get_object(Bucket=BUCKET, Key="captures/cap_abcdef.bin")["Body"].read()
    assert b"selfie" not in raw  # encrypted before it reaches the bucket
    assert store.get(ref) == b"selfie"
    stored = store.stored_at(ref)
    assert abs(stored - time.time()) < 5

    rotating = S3CaptureStore(BUCKET, f"{new},{old}", client=s3)
    assert rotating.rotate_keys() == 1
    assert S3CaptureStore(BUCKET, new, client=s3).get(ref) == b"selfie"
    assert rotating.stored_at(ref) == pytest.approx(stored, abs=0.01)  # retention clock unchanged
    with pytest.raises(CaptureIntegrityError):
        S3CaptureStore(BUCKET, old, client=s3).get(ref)
    with pytest.raises(CaptureIntegrityError):
        rotating.get(ref, expected_sha256="0" * 64)


def test_s3_store_rejects_foreign_or_missing_refs(s3):
    store = S3CaptureStore(BUCKET, Fernet.generate_key().decode(), client=s3)
    for ref in ["local://cap_abcdef", "s3://other-bucket/captures/cap_abcdef.bin",
                f"s3://{BUCKET}/secrets/key.bin", f"s3://{BUCKET}/captures/cap_missing.bin"]:
        with pytest.raises(CaptureNotFound):
            store.get(ref)
    ref = store.put("cap_old_one", b"x")
    assert store.purge(retention_sec=3600) == 0
    assert store.purge(retention_sec=-1) == 1
    with pytest.raises(CaptureNotFound):
        store.stored_at(ref)


def test_logs_go_to_stdout_with_dash(capsys, tmp_path):
    PredictionLogger("-").log({"task": "capture_access", "outcome": "served"})
    line = capsys.readouterr().out.strip()
    assert json.loads(line)["outcome"] == "served"
    assert not any(tmp_path.iterdir())


def test_signing_key_from_environment(test_settings):
    pem = ResultSigner.generate_dev_key().decode()
    test_settings.RESULT_SIGNING_PRIVATE_KEY = SecretStr(pem.replace("\n", "\\n"))  # single-line secret form
    signer = build_signer(test_settings)
    assert signer.verify(signer.sign({"ok": True}))["ok"] is True
    assert not signer.kid.endswith("-dev")
