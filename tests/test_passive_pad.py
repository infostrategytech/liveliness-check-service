

import io
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import settings
from app.main import app
from app.schemas.liveness import FaceBox
from app.services.anti_spoofing.crop import auxiliary_spoof_forensics, pad_crop_bgr_nchw
from app.services.anti_spoofing.passive_pad import PassivePADService
from app.services.liveness_challenge import CHALLENGE_CATALOG, GENERIC_SECURITY_MESSAGE, LivenessChallengeManager


client = TestClient(app)


def _sample_rgb(seed: int = 1, sx: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.full((320, 320, 3), 135, dtype=np.uint8)
    arr[::8, ::8] = 165
    cx, cy = 160 + sx, 160
    yy, xx = np.ogrid[:320, :320]
    arr[((xx - cx) / 70.0) ** 2 + ((yy - cy) / 85.0) ** 2 <= 1.0] = [165, 125, 95]
    arr = np.clip(arr.astype(np.int16) + rng.integers(-5, 6, size=arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _to_jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_pad_crop_is_bgr_80x80_float_0_255():
    arr = np.zeros((200, 200, 3), dtype=np.uint8)
    arr[:, :, 0] = 200  # pure Red in RGB -> must land in channel 2 (R) after RGB->BGR
    tensor = pad_crop_bgr_nchw(Image.fromarray(arr), box=FaceBox(50, 50, 80, 80), scale=2.7, out_size=80)
    assert tensor.shape == (1, 3, 80, 80)
    assert tensor.dtype == np.float32
    assert float(tensor[0, 2].mean()) > 190.0 and float(tensor[0, 0].mean()) < 5.0
    forensics = auxiliary_spoof_forensics(Image.fromarray(arr), box=FaceBox(50, 50, 80, 80))
    assert "high_freq_energy_ratio" in forensics and "specular_clip_ratio" in forensics


def test_minifas_ensemble_inference_and_bands():
    if not (settings.PAD_V2_MODEL_PATH.is_file() and settings.PAD_V1SE_MODEL_PATH.is_file()):
        return
    pad = PassivePADService(settings.PAD_V2_MODEL_PATH, settings.PAD_V1SE_MODEL_PATH)
    assert len(pad.models) == 2
    res = pad.evaluate_frame(_sample_rgb(7), face_box=FaceBox(85, 70, 150, 180))
    assert res["band"] in ("GENUINE", "INCONCLUSIVE", "SUSPECTED_SPOOF")
    assert 0.0 <= res["live_score"] <= 1.0
    assert abs((res["live_score"] + res["spoof_score"]) - 1.0) < 1e-3
    assert set(res["per_model"].keys()) == {"minifasnet_v2", "minifasnet_v1se"}

    seq = pad.evaluate_sequence([_sample_rgb(1), _sample_rgb(2, 10)], [FaceBox(85, 70, 150, 180)] * 2)
    assert seq["band"] in ("GENUINE", "INCONCLUSIVE", "SUSPECTED_SPOOF")
    assert len(seq["frame_live_scores"]) == 2


def test_challenge_manager_blocks_screen_replay_via_pad_service():
    class _SpoofPAD:
        model_version = "pad_test"
        def evaluate_sequence(self, images, face_boxes):
            return {"band": "SUSPECTED_SPOOF", "mean_live_score": 0.12, "min_live_score": 0.08, "spoof_frame_count": 4, "frame_live_scores": [0.1] * 4, "model_version": self.model_version}

    mgr = LivenessChallengeManager()
    s = mgr.create_session()
    codes = [c["code"] for c in s["challenges"]]
    box = {"x": 85, "y": 70, "width": 150, "height": 180}
    nf = _to_jpeg(_sample_rgb(1, 0))
    sfs = [_to_jpeg(_sample_rgb(2, -16)), _to_jpeg(_sample_rgb(3, 16)), _to_jpeg(_sample_rgb(4, 12))]
    tel = {"neutral_box": box, "step_boxes": [box] * 3, "steps": [{"code": c, "trace": []} for c in codes]}
    res = mgr.verify_submission(s["session_id"], s["nonce"], nf, sfs, tel, pad_service=_SpoofPAD())
    assert res["reason_code"] == "PASSIVE_PAD_SPOOF"
    assert res["user_message"] == GENERIC_SECURITY_MESSAGE


def test_passive_liveness_api_route():
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["passive_pad_ready"] is True

    r = client.post(
        "/api/liveness/passive",
        files={"image": ("frame.jpg", _to_jpeg(_sample_rgb(9)), "image/jpeg")},
        data={"face_x": "85", "face_y": "70", "face_width": "150", "face_height": "180"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("SUCCESSFUL", "STEP_UP_REQUIRED", "FAILED", "RECAPTURE")
    assert body["reason_code"] is not None


    r_an = client.post(
        "/api/analyze",
        files={"image": ("frame.jpg", _to_jpeg(_sample_rgb(10)), "image/jpeg")},
        data={"face_x": "85", "face_y": "70", "face_width": "150", "face_height": "180"},
    )
    assert r_an.status_code == 200 and r_an.json()["passive_pad"]["band"] in ("GENUINE", "INCONCLUSIVE", "SUSPECTED_SPOOF")

    r_pf = client.post(
        "/api/pad-frame",
        files={"image": ("frame.jpg", _to_jpeg(_sample_rgb(11)), "image/jpeg")},
        data={"face_x": "85", "face_y": "70", "face_width": "150", "face_height": "180"},
    )
    assert r_pf.status_code == 200 and "live_score" in r_pf.json()
