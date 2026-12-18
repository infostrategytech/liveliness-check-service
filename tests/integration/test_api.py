def test_health_reports_components_without_failing(make_client):
    client, _ = make_client()
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("ok", "degraded")
    assert set(body["components"]) == {"frame_assessor", "occlusion_gate", "pad_model", "face_match"}
    assert body["liveness_challenges_available"] == 6
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-request-id"]


def test_config_index_and_ops(make_client):
    client, _ = make_client()
    cfg = client.get("/config.json").json()
    assert "fps" in cfg
    # The browser and mobile capture guide use the same positioning rule as the server.
    assert cfg["positioning"] == {"min_ratio": 0.25, "max_ratio": 0.75, "center_tolerance": 0.15,
                                  "min_face_px": 112.0, "edge_margin": 0.02}
    assert "Liveness &amp; Face Match Console" in client.get("/").text
    assert client.get("/metrics").status_code == 200
    models = client.get("/v1/models").json()["models"]
    assert models["face_embedder"]["commercial_use"] is False
    assert client.get("/.well-known/jwks.json").json()["keys"][0]["alg"] == "ES256"
    assert client.get("/models/unknown.bin").status_code == 404


def test_challenge_catalog_and_retired_routes(make_client):
    client, _ = make_client()
    assert len(client.get("/v1/liveness/challenges").json()["challenges"]) == 6
    for path in ("/api/liveness/passive", "/api/liveness/verify", "/api/liveness/session"):
        assert client.post(path).status_code in (404, 405)


def test_missing_registry_is_reported_not_a_500(tmp_path):
    from fastapi.testclient import TestClient

    from liveness_service.config.settings import Settings
    from liveness_service.main import create_app

    settings = Settings(_env_file=None, ENVIRONMENT="dev", WARMUP_ON_STARTUP=False,
                        MODEL_REGISTRY_PATH=tmp_path / "configs" / "models.yaml")
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        health = client.get("/api/health")
        assert health.status_code == 200 and health.json()["status"] == "degraded"
        assert client.get("/api/ready").status_code == 503
        for path in ("/v1/models", "/models/face_landmarker.task", "/models/thresholds.json"):
            assert client.get(path).status_code == 503


def test_ready_reports_broken_capture_settings(tmp_path):
    from fastapi.testclient import TestClient

    from liveness_service.config.settings import Settings
    from liveness_service.main import create_app

    settings = Settings(_env_file=None, ENVIRONMENT="dev", WARMUP_ON_STARTUP=False, CAPTURE_STORE_BACKEND="local",
                        CAPTURE_STORE_DIR=tmp_path / "captures", CAPTURE_ENCRYPTION_KEY="not-a-fernet-key",
                        REDIS_URL="redis://127.0.0.1:1/0")
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        infra = client.get("/api/health").json()["infrastructure"]
        assert infra["capture_store"]["ready"] is False and "Fernet" in infra["capture_store"]["error"]
        assert infra["session_store"]["ready"] is False
        assert infra["result_signing"]["persistent_key"] is False
        assert client.get("/api/ready").status_code == 503
