import base64
import hashlib

import jwt
import pytest

from liveness_service.pipelines.face_match import FaceMatchPipeline
from liveness_service.security import ResultSigner
from tests.conftest import SERVICE_KEY as KEY
from tests.fakes import LENIENT, FakeEmbedder, FakeLocator, jpeg, pair_with_score


@pytest.fixture
def ctx(make_client, test_settings):
    embedder = FakeEmbedder()
    pipeline = FaceMatchPipeline(FakeLocator(), embedder, selfie_policy=LENIENT, id_policy=LENIENT)
    signer = ResultSigner("ES256", "test", private_pem=ResultSigner.generate_dev_key())
    client, container = make_client(face_match=pipeline, signer=signer)
    selfie = jpeg(7)
    ref = container.capture_store.put("liv_abc123", selfie)
    body = {
        "request_id": "fm_1", "kyc_session_id": "kyc_1", "liveness_session_id": "liv_1",
        "capture_ref": ref, "capture_sha256": hashlib.sha256(selfie).hexdigest(),
        "id_document": {"type": "BVN", "photo_base64": base64.b64encode(jpeg(8)).decode(),
                        "provider": "test", "fetched_at": "2026-12-07T11:05:02Z"},
        "threshold": 0.42, "threshold_version": "thr_test",
    }
    yield client, body, embedder, signer, test_settings.PREDICTION_LOG_PATH


def post(client, body, key=KEY, **headers):
    return client.post("/v1/face-match", json=body, headers={"X-Service-Key": key, **headers})


def test_requires_service_key(ctx):
    client, body, *_ = ctx
    assert post(client, body, key="wrong").status_code == 401


def test_match_is_signed_and_verifiable(ctx):
    client, body, embedder, signer, log_path = ctx
    embedder.vectors = pair_with_score(0.81)
    r = post(client, body)
    assert r.status_code == 200
    data = r.json()
    assert data["reason_code"] == "MATCH_ABOVE_THRESHOLD"
    assert data["threshold_version"] == "thr_test" and data["threshold_applied"] == 0.42
    jwk = client.get("/.well-known/jwks.json").json()["keys"][0]
    public = jwt.algorithms.ECAlgorithm.from_jwk(jwk)
    claims = jwt.decode(data["signature"], public, algorithms=["ES256"])
    assert claims["result"]["similarity_score"] == data["similarity_score"]
    assert '"reason_code":"MATCH_ABOVE_THRESHOLD"' in log_path.read_text()


def test_idempotent_replay_and_conflict(ctx):
    client, body, embedder, *_ = ctx
    embedder.vectors = pair_with_score(0.2)
    first = post(client, body).json()
    assert post(client, body).json() == first  # embedder queue is empty, so this came from the cache
    changed = {**body, "threshold": 0.5}
    assert post(client, changed).status_code == 409


def test_missing_id_photo(ctx):
    client, body, *_ = ctx
    body["id_document"]["photo_base64"] = None
    assert post(client, body).json()["reason_code"] == "ID_PHOTO_UNAVAILABLE"


def test_tampered_capture_is_tech_error(ctx):
    client, body, *_ = ctx
    body["capture_sha256"] = "0" * 64
    data = post(client, body).json()
    assert data["status"] == "ERROR" and data["reason_code"] == "COMPARISON_TECH_ERROR"


def test_bad_base64_rejected(ctx):
    client, body, *_ = ctx
    body["id_document"]["photo_base64"] = "%%%"
    assert post(client, body).status_code == 422


def test_demo_face_match_runs_same_path_and_verifies_signature(make_client, test_settings):
    test_settings.ENABLE_DEMO_ENDPOINTS = True
    embedder = FakeEmbedder(pair_with_score(0.71))
    pipeline = FaceMatchPipeline(FakeLocator(), embedder, selfie_policy=LENIENT, id_policy=LENIENT)
    client, _ = make_client(face_match=pipeline)
    r = client.post("/api/demo/face-match", data={"threshold": "0.5", "id_type": "NIN"},
                    files={"selfie": ("me.jpg", jpeg(1), "image/jpeg"), "id_photo": ("id.jpg", jpeg(2), "image/jpeg")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["response"]["reason_code"] == "MATCH_ABOVE_THRESHOLD"
    assert body["signature_valid"] is True
    assert body["diagnostics"]["selfie_metrics"]["inter_eye_px"] > 0


def test_demo_disabled_by_default(make_client):
    client, _ = make_client()
    files = {"id_photo": ("id.jpg", jpeg(2), "image/jpeg")}
    assert client.post("/api/demo/face-match", files=files).status_code == 404
