
import io
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


client = TestClient(app)


def test_health_config_and_assets():
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["liveness_challenges_available"] == 6
    assert body["local_landmarker_ready"] is True
    assert r_health.headers["x-content-type-options"] == "nosniff"

    r_cfg = client.get("/config.json")
    assert r_cfg.status_code == 200
    assert "confidence" in r_cfg.json() and "fps" in r_cfg.json()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "In-House Liveness Check" in r_home.text


def test_liveness_session_and_catalog_routes():
    r_cat = client.get("/api/liveness/challenges")
    assert r_cat.status_code == 200
    assert len(r_cat.json()["challenges"]) == 6

    r_sess = client.post("/api/liveness/session?num_challenges=3")
    assert r_sess.status_code == 200
    data = r_sess.json()
    assert data["session_id"].startswith("liv_")
    assert len(data["challenges"]) == 3
    assert data["nonce"]


def test_analyze_route():
    arr = np.full((320, 320, 3), 140, dtype=np.uint8)
    arr[::4, ::4] = 200
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    r = client.post(
        "/api/analyze",
        files={"image": ("frame.jpg", buf.getvalue(), "image/jpeg")},
        data={"face_x": "60", "face_y": "60", "face_width": "180", "face_height": "180"},
    )
    assert r.status_code == 200
    payload = r.json()
    assert payload["status"] in ("OK", "RECAPTURE")
    assert payload["reason_code"] is not None
