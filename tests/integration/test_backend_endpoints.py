"""Backend and CMS endpoints: session results, CMS capture access, shadow-mode face match."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time

import pytest
from pydantic import SecretStr

from liveness_service.pipelines.face_match import FaceMatchPipeline
from liveness_service.security import ResultSigner
from tests.conftest import SERVICE_KEY
from tests.fakes import LENIENT, FakeEmbedder, FakeLocator, jpeg, pair_with_score

CMS_KEY = "cms-test-key"


@pytest.fixture
def signer():
    return ResultSigner("ES256", "test", private_pem=ResultSigner.generate_dev_key())


def test_session_result_endpoint(make_client, signer):
    client, container = make_client(signer=signer)
    store = container.session_store
    sid = store.create()["session_id"]
    store.bind(sid, "kyc_9", "a" * 64)
    assert client.get(f"/v1/liveness/sessions/{sid}/result").status_code == 401
    h = {"X-Service-Key": SERVICE_KEY}
    assert client.get(f"/v1/liveness/sessions/{sid}/result", headers=h).json()["status"] == "IN_PROGRESS"
    store._sessions[sid].expires_at = time.time() - 1
    body = client.get(f"/v1/liveness/sessions/{sid}/result", headers=h).json()
    assert body["status"] == "EXPIRED" and body["kyc_session_id"] == "kyc_9"
    assert signer.verify(body["signature"])["status"] == "EXPIRED"
    assert client.get("/v1/liveness/sessions/liv_nope/result", headers=h).status_code == 404


@pytest.fixture
def cms(make_client, test_settings):
    test_settings.CMS_API_KEYS = SecretStr(CMS_KEY)
    test_settings.CAPTURE_AUDIT_LOG_PATH = test_settings.CAPTURE_STORE_DIR.parent / "audit.jsonl"
    client, container = make_client()
    data = jpeg(3)
    ref = container.capture_store.put("cap_cms_1", data)
    return client, container, ref, data, test_settings.CAPTURE_AUDIT_LOG_PATH


def _get(client, ref, key=CMS_KEY, actor="staff_42", reason="dispute #881", **params):
    headers = {k: v for k, v in {"X-CMS-Key": key, "X-Actor-Id": actor, "X-Access-Reason": reason}.items() if v}
    return client.get("/v1/cms/captures", params={"capture_ref": ref, **params}, headers=headers)


def test_cms_capture_access_is_authenticated_and_audited(cms):
    client, container, ref, data, audit = cms
    assert _get(client, ref, key=SERVICE_KEY).status_code == 401  # Backend's key is not a CMS key
    assert _get(client, ref, actor=None).status_code == 400
    r = _get(client, ref, capture_sha256=hashlib.sha256(data).hexdigest())
    assert r.status_code == 200 and r.content == data
    assert r.headers["content-type"] == "image/jpeg" and r.headers["cache-control"] == "no-store"
    assert _get(client, ref, capture_sha256="0" * 64).status_code == 409
    assert _get(client, "local://cap_missing").status_code == 404
    os.utime(container.settings.CAPTURE_STORE_DIR / "cap_cms_1.bin", (1, 1))
    assert _get(client, ref).status_code == 410
    outcomes = [json.loads(line)["outcome"] for line in audit.read_text().splitlines()]
    assert outcomes == ["unauthorized", "missing_actor_or_reason", "served", "integrity_failed", "not_found",
                        "expired"]
    assert "staff_42" in audit.read_text()


@pytest.fixture
def shadow(make_client, test_settings, signer):
    embedder = FakeEmbedder()
    pipeline = FaceMatchPipeline(FakeLocator(), embedder, selfie_policy=LENIENT, id_policy=LENIENT)
    client, _ = make_client(face_match=pipeline, signer=signer)
    body = {
        "request_id": "fm_s1", "kyc_session_id": "kyc_1", "liveness_session_id": "liv_1",
        "shadow": True, "selfie_base64": base64.b64encode(jpeg(7)).decode(),
        "id_document": {"type": "NIN", "photo_base64": base64.b64encode(jpeg(8)).decode(),
                        "provider": "test", "fetched_at": "2026-12-10T09:00:00Z"},
        "threshold": 0.42, "threshold_version": "thr_test",
    }
    return client, body, embedder, test_settings


def _fm(client, body):
    return client.post("/v1/face-match", json=body, headers={"X-Service-Key": SERVICE_KEY})


def test_shadow_selfie_only_when_enabled_and_marked(shadow, signer):
    client, body, embedder, settings = shadow
    assert _fm(client, body).status_code == 403
    assert _fm(client, {**body, "shadow": False}).status_code == 422  # selfie_base64 needs shadow=true
    settings.FACE_MATCH_SHADOW_ENABLED = True
    client.app.state.container._cache.pop("face_match_service", None)
    embedder.vectors = pair_with_score(0.8)
    r = _fm(client, body)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["shadow"] is True and data["reason_code"] == "MATCH_ABOVE_THRESHOLD"
    assert signer.verify(data["signature"])["shadow"] is True
    both = {**body, "request_id": "fm_s2", "capture_ref": "local://cap_x", "capture_sha256": "a" * 64}
    assert _fm(client, both).status_code == 422
