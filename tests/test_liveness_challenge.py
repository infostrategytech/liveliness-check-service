
import io
import time
import numpy as np
from PIL import Image

from app.services.liveness_challenge import CHALLENGE_CATALOG, GENERIC_SECURITY_MESSAGE, LivenessChallengeManager


def _frame(seed: int, sx: int = 0, sy: int = 0, bg: int = 135, eyes_closed: bool = False, mouth_open: bool = False) -> bytes:
    rng = np.random.default_rng(seed)
    arr = np.full((320, 320, 3), bg, dtype=np.uint8)
    arr[::8, ::8] = np.clip(bg + 25, 0, 255)
    cx, cy = 160 + sx, 160 + sy
    yy, xx = np.ogrid[:320, :320]
    arr[((xx - cx) / 70.0) ** 2 + ((yy - cy) / 85.0) ** 2 <= 1.0] = [165, 125, 95]
    if not eyes_closed:
        arr[((xx - (cx - 24)) ** 2 + (yy - (cy - 18)) ** 2) <= 64] = [35, 30, 28]
        arr[((xx - (cx + 24)) ** 2 + (yy - (cy - 18)) ** 2) <= 64] = [35, 30, 28]
    else:
        arr[(np.abs(yy - (cy - 18)) <= 2) & (np.abs(xx - (cx - 24)) <= 10)] = [60, 45, 38]
        arr[(np.abs(yy - (cy - 18)) <= 2) & (np.abs(xx - (cx + 24)) <= 10)] = [60, 45, 38]
    mr = 225.0 if mouth_open else 64.0
    arr[((xx - cx) ** 2) / 420.0 + ((yy - (cy + 30)) ** 2) / mr <= 1.0] = [45, 25, 25] if mouth_open else [120, 60, 55]
    arr = np.clip(arr.astype(np.int16) + rng.integers(-4, 5, size=arr.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _valid_trace(code: str) -> list:
    spec = CHALLENGE_CATALOG[code]
    metric, thr, neg = spec["metric"], spec["threshold"], spec["direction"] == "negative"
    peak = -(thr + 8.0) if neg else (thr + (8.0 if metric in ("yaw", "pitch") else 0.25))
    base = {"yaw": 0.0, "pitch": 0.0, "smile": 0.05, "blink": 0.04, "jaw_open": 0.03, "face_count": 1}
    out = [{**base, "t_ms": i * 60} for i in range(4)]
    out += [{**base, "t_ms": (4 + i) * 60, metric: peak} for i in range(6)]
    out += [{**base, "t_ms": (10 + i) * 60} for i in range(3)]
    return out


BOX = {"x": 85, "y": 70, "width": 150, "height": 180}


def test_happy_path_and_cross_session_replay_blocked():
    mgr = LivenessChallengeManager(num_challenges=3, session_ttl_sec=60, max_attempts=3)
    s1 = mgr.create_session()
    codes = [c["code"] for c in s1["challenges"]]
    assert len(codes) == 3 and len(set(codes)) == 3

    nf = _frame(1)
    sfs = [
        _frame(
            2 + i,
            sx=(-16 if c == "TURN_LEFT" else (16 if c == "TURN_RIGHT" else 0)),
            sy=(-12 if c == "NOD_UP" else 0),
            eyes_closed=(c == "BLINK"),
            mouth_open=(c in ("SMILE", "OPEN_MOUTH")),
        )
        for i, c in enumerate(codes)
    ]
    tel = {"neutral_box": BOX, "step_boxes": [BOX] * 3, "steps": [{"code": c, "trace": _valid_trace(c)} for c in codes]}

    ok = mgr.verify_submission(s1["session_id"], s1["nonce"], nf, sfs, tel)
    assert ok["status"] == "SUCCESSFUL" and ok["verified_selfie_sha256"]

    # Verify replay attempts across sessions use the generic security response.
    s2 = mgr.create_session()
    c2 = [c["code"] for c in s2["challenges"]]
    tel2 = {"neutral_box": BOX, "step_boxes": [BOX] * 3, "steps": [{"code": c, "trace": _valid_trace(c)} for c in c2]}
    rep = mgr.verify_submission(s2["session_id"], s2["nonce"], nf, sfs, tel2)
    assert rep["reason_code"] == "REPLAY_ATTACK_DETECTED"
    assert rep["user_message"] == GENERIC_SECURITY_MESSAGE


def test_duplicate_frame_order_splice_and_expiry():
    mgr = LivenessChallengeManager(num_challenges=3, session_ttl_sec=60, max_attempts=3)
    s_dup = mgr.create_session()
    c_dup = [c["code"] for c in s_dup["challenges"]]
    img = _frame(50)
    tel_dup = {"neutral_box": BOX, "step_boxes": [BOX] * 3, "steps": [{"code": c, "trace": _valid_trace(c)} for c in c_dup]}
    assert mgr.verify_submission(s_dup["session_id"], s_dup["nonce"], img, [img] * 3, tel_dup)["reason_code"] == "DUPLICATE_FRAME_REPLAY"

    s_ord = mgr.create_session()
    c_ord = [c["code"] for c in s_ord["challenges"]]
    nf, sfs = _frame(10), [_frame(11, -18), _frame(12, 18), _frame(13, 0, -14)]
    tel_bad = {"neutral_box": BOX, "step_boxes": [BOX] * 3, "steps": [{"code": c, "trace": _valid_trace(c)} for c in reversed(c_ord)]}
    res_ord = mgr.verify_submission(s_ord["session_id"], s_ord["nonce"], nf, sfs, tel_bad)
    assert res_ord["reason_code"] == "CHALLENGE_ORDER_MISMATCH" and res_ord["can_retry"] and res_ord["next_nonce"]

    # Check that a lighting splice with a reused nonce is rejected.
    sfs_splice = [_frame(21, -18, bg=240), _frame(22, 18), _frame(23, 0, -14)]
    tel_ok = {"neutral_box": BOX, "step_boxes": [BOX] * 3, "steps": [{"code": c, "trace": _valid_trace(c)} for c in c_ord]}
    assert mgr.verify_submission(s_ord["session_id"], res_ord["next_nonce"], nf, sfs_splice, tel_ok)["reason_code"] == "LIGHTING_DISCONTINUITY"

    # Verify expired sessions are rejected.
    mgr_exp = LivenessChallengeManager(num_challenges=3, session_ttl_sec=0)
    s_exp = mgr_exp.create_session()
    time.sleep(0.05)
    assert mgr_exp.verify_submission(s_exp["session_id"], s_exp["nonce"], nf, sfs, tel_ok)["status"] == "EXPIRED"


def test_mid_challenge_glasses_rejected_on_server():
    class _FakeOcc:
        model_version = "test_v1"
        def __init__(self): self.n = 0
        def analyze_frame(self, img, face_box=None):
            self.n += 1
            if self.n == 3:
                return {"status": "RECAPTURE", "reason_code": "GLASSES_DETECTED", "instruction": "Take off your glasses",
                        "probabilities": {"glasses": 0.92, "covered_lower_face": 0.01, "other_occlusion": 0.02},
                        "occlusion_flags": {"glasses": True, "covered_lower_face": False, "other_occlusion": False},
                        "quality": {"suitable": True, "flags": []}}
            return {"status": "OK", "reason_code": "FRAME_ACCEPTABLE", "instruction": None,
                    "probabilities": {"glasses": 0.02, "covered_lower_face": 0.01, "other_occlusion": 0.02},
                    "occlusion_flags": {"glasses": False, "covered_lower_face": False, "other_occlusion": False},
                    "quality": {"suitable": True, "flags": []}}

    mgr = LivenessChallengeManager()
    s = mgr.create_session()
    codes = [c["code"] for c in s["challenges"]]
    tel = {"neutral_box": BOX, "step_boxes": [BOX] * 3, "steps": [{"code": c, "trace": _valid_trace(c)} for c in codes]}
    res = mgr.verify_submission(s["session_id"], s["nonce"], _frame(61), [_frame(62, -18), _frame(63, 18), _frame(64, 0, -14)], tel, occlusion_service=_FakeOcc())
    assert res["reason_code"] == "GLASSES_DETECTED" and res["details"]["frame"] == "step_1"
