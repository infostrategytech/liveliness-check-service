"""Capture-trace state machine, movement metrics and server-derived evidence (ported from PR #5)."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from liveness_service.pipelines.frame_assessment.positioning import assess_position, positioning_metrics
from liveness_service.pipelines.liveness.catalog import pick_random_challenges
from liveness_service.pipelines.liveness.evidence import ChallengeEvidenceError, ServerEvidenceBuilder
from liveness_service.pipelines.liveness.movement import MovementUnavailable, measure_movement
from liveness_service.pipelines.liveness.session_store import InMemorySessionStore
from liveness_service.pipelines.liveness.state_machine import DEFAULT_VERIFIER, evaluate_capture_trace


def trace(values, metric="pitch", gap=100):
    return [{"t_ms": i * gap, "face_count": 1, metric: v} for i, v in enumerate(values)]


# State machine
def test_relative_pose_needs_return_to_neutral():
    assert evaluate_capture_trace("NOD_UP", trace([-8] * 3 + [7] * 4 + [-8]))[0]
    ok, reason, _ = evaluate_capture_trace("NOD_UP", trace([-8] * 3 + [7] * 4))
    assert not ok and reason == "RETURN_TO_NEUTRAL"


def test_so3_quaternion_trace_handles_low_tilted_phone_baseline():
    import numpy as np
    from liveness_service.pipelines.frame_assessment.head_pose import (
        RIGID_CANONICAL_POINTS,
        challenge_pose,
        estimate_pose_with_quaternion,
    )
    from tests.parity.generate_cases import pose_matrix

    r_base = pose_matrix(0.0, 32.0, 20.0, 1.0, [0, 0, 0])[:3, :3]  # phone held low (-32 pitch) & rolled +20 deg
    r_left = r_base @ pose_matrix(15.0, 0.0, 0.0, 1.0, [0, 0, 0])[:3, :3]
    r_up = r_base @ pose_matrix(0.0, -12.0, 0.0, 1.0, [0, 0, 0])[:3, :3]

    def sample(rmat, t_ms):
        max_id = max(i for i, _ in RIGID_CANONICAL_POINTS) + 1
        pts = [{"x": 0.5, "y": 0.5, "z": 0.0} for _ in range(max_id)]
        for idx, pt in RIGID_CANONICAL_POINTS:
            rot = rmat @ np.array(pt, dtype=np.float64) * 15.0
            pts[idx] = {"x": 0.5 + float(rot[0]) / 1280, "y": 0.5 - float(rot[1]) / 720, "z": -float(rot[2]) / 1280}
        raw, q = estimate_pose_with_quaternion(pts, 1280, 720)
        ch = challenge_pose(raw)
        return {"t_ms": t_ms, "face_count": 1, "yaw": ch["yaw"], "pitch": ch["pitch"], "pose_q": q}

    turn_trace = [sample(r_base, i * 100) for i in range(3)] + [sample(r_left, i * 100) for i in range(3, 7)] + [sample(r_base, 700)]
    up_trace = [sample(r_base, i * 100) for i in range(3)] + [sample(r_up, i * 100) for i in range(3, 7)] + [sample(r_base, 700)]
    assert evaluate_capture_trace("TURN_LEFT", turn_trace)[0]
    assert evaluate_capture_trace("NOD_UP", up_trace)[0]


def test_insufficient_hold():
    assert evaluate_capture_trace("NOD_UP", trace([0] * 3 + [15] * 2 + [0]))[1] == "CHALLENGE_NOT_HELD"


def test_frame_gap():
    assert evaluate_capture_trace("NOD_UP", trace([0] * 3 + [15] * 4 + [0], gap=600))[1] == "NEUTRAL_NOT_STABLE"
    samples = trace([0] * 3 + [15] * 4 + [0])
    for s in samples[4:]:
        s["t_ms"] += 600
    assert evaluate_capture_trace("NOD_UP", samples)[1] == "FRAME_GAP_TOO_LARGE"


def test_blink_pulse():
    assert evaluate_capture_trace("BLINK", trace([.05] * 3 + [.8, .05], "blink"))[0]


def test_unstable_baseline():
    assert evaluate_capture_trace("NOD_UP", trace([0, 15, 0] + [15] * 4 + [0]))[1] == "NEUTRAL_NOT_STABLE"


@pytest.mark.parametrize("bad,reason", [
    ([{"t_ms": 0, "face_count": 1}] * 3, "INSUFFICIENT_TRACE"),  # metric missing
    (trace([0, 0, 0, 0])[::-1], "INVALID_TIMESTAMPS"),
    ([{**s, "face_count": 2} for s in trace([0] * 5)], "INVALID_FACE_COUNT"),
])
def test_malformed_traces_fail_cleanly(bad, reason):
    assert evaluate_capture_trace("NOD_UP", bad)[1] == reason


def test_instruction_text_follows_phase():
    _, reason, details = evaluate_capture_trace("TURN_LEFT", trace([0] * 3 + [12], "yaw"))
    assert "other way" in DEFAULT_VERIFIER.instruction("TURN_LEFT", reason, details)
    _, reason, details = evaluate_capture_trace("TURN_LEFT", trace([0] * 3 + [-20] * 5, "yaw"))
    assert DEFAULT_VERIFIER.instruction("TURN_LEFT", reason, details).startswith("Good! Look straight")


# Catalog
def test_three_challenges_always_include_both_turns():
    for _ in range(50):
        picked = pick_random_challenges(3)
        assert {"TURN_LEFT", "TURN_RIGHT"} <= set(picked) and len(set(picked)) == 3


# Positioning
def box(iw, ih, w, h, cx=.5, cy=.5):
    return SimpleNamespace(x=iw * cx - w / 2, y=ih * cy - h / 2, width=w, height=h)


@pytest.mark.parametrize("iw,ih,w,h", [(1280, 720, 300, 330), (720, 1280, 300, 330), (640, 480, 160, 180),
                                       (1080, 1920, 350, 400), (2048, 1536, 500, 550)])
def test_positioning_device_shapes(iw, ih, w, h):
    assert assess_position(box(iw, ih, w, h), iw, ih) == "OK"


@pytest.mark.parametrize("w,h,cx,cy,expected", [
    (100, 120, .5, .5, "FACE_TOO_FAR"), (560, 580, .5, .5, "FACE_TOO_CLOSE"),
    (300, 330, .7, .5, "FACE_NOT_CENTERED"), (300, 330, .5, .7, "FACE_NOT_CENTERED"),
    (300, 330, .1, .5, "FACE_OUT_OF_FRAME"), (300, 330, .5, .6, "OK"), (0, 330, .5, .5, "INVALID_FACE_BOX")])
def test_positioning_rejections(w, h, cx, cy, expected):
    assert assess_position(box(1280, 720, w, h, cx, cy), 1280, 720) == expected


def test_positioning_metrics_report_thresholds():
    m = positioning_metrics(box(1280, 720, 360, 400), 1280, 720)
    assert m["face_ratio"] == 0.5 and m["thresholds"]["min_face_px"] == 112


# Movement
def assessment(smile=0.1, yaw=0.0, status="OK", reason="OK", faces=1):
    return {"status": status, "reason_code": reason, "instruction": "x", "face_count": faces,
            "image": {"width": 640, "height": 480},
            "face": {"box": {"x": 10, "y": 10, "width": 200, "height": 200}},
            "head_pose": {"yaw": yaw, "pitch": 0, "roll": 0},
            "landmarks": {"blendshapes": {"mouthSmileLeft": smile, "mouthSmileRight": smile,
                                          "eyeBlinkLeft": 0, "eyeBlinkRight": 0, "jawOpen": 0}}}


def test_movement_mirrors_yaw_and_requires_blendshapes():
    m = measure_movement(assessment(yaw=12))
    assert m["yaw"] == -12 and m["yaw_camera"] == 12 and m["smile"] == 0.1
    bad = assessment()
    bad["landmarks"]["blendshapes"] = {}
    with pytest.raises(MovementUnavailable):
        measure_movement(bad)


# Server-derived evidence
def builder_for(fn):
    assessor = Mock()
    assessor.analyze.side_effect = lambda data, **_: fn(data)
    return ServerEvidenceBuilder(assessor, decode=lambda data: data)


def smile_frames(extra=()):
    return ([(100 * i, f"neutral{i}".encode()) for i in range(3)]
            + [(100 * i, f"target{i}".encode()) for i in range(3, 7)] + list(extra) + [(900, b"neutral_end")])


def by_name(data):
    if data.startswith(b"blur"):
        return assessment(status="RECAPTURE", reason="IMAGE_BLURRY")
    if data.startswith(b"two"):
        return assessment(status="RECAPTURE", reason="MULTIPLE_FACES", faces=2)
    return assessment(smile=.7 if data.startswith(b"target") else .1)


def test_server_derived_smile_picks_peak_frame():
    derived = builder_for(by_name).build(b"neutral", [smile_frames() + [(1500, b"neutral_late")]], ["SMILE"])
    assert derived.diagnostics[0]["frames_read"] == 8  # stopped once the smile was confirmed
    assert derived.step_frames[0].startswith(b"target")
    assert derived.telemetry["steps"][0]["trace"][3]["smile"] == .7
    assert derived.diagnostics[0]["reason"] == "STEP_VERIFIED"


def test_server_derived_rejects_no_movement():
    with pytest.raises(ChallengeEvidenceError) as err:
        builder_for(by_name).build(b"neutral", [[(i * 100, b"neutral") for i in range(5)]], ["SMILE"])
    assert err.value.reason == "CHALLENGE_NOT_HELD"


def test_blurry_frame_is_skipped_but_second_face_fails():
    derived = builder_for(by_name).build(b"neutral", [smile_frames([(800, b"blur")])], ["SMILE"])
    assert derived.diagnostics[0]["skipped"] == 1
    with pytest.raises(ChallengeEvidenceError) as err:
        builder_for(by_name).build(b"neutral", [smile_frames([(800, b"two")])], ["SMILE"])
    assert err.value.reason == "INVALID_FACE_COUNT"


def test_too_many_unusable_frames_fail():
    # Mostly unusable frames and no confirmed movement: reported as unusable, not as "not held".
    group = [(100 * i, b"neutral") for i in range(3)] + [(300 + 10 * i, b"blur") for i in range(5)]
    with pytest.raises(ChallengeEvidenceError) as err:
        builder_for(by_name).build(b"neutral", [group], ["SMILE"])
    assert err.value.reason == "CHALLENGE_FRAMES_UNUSABLE"


# Session binding
def test_session_binding():
    store = InMemorySessionStore()
    s = store.create()
    assert store.bind(s["session_id"], "kyc", "hash") and not store.bind(s["session_id"], "kyc2", "hash")
    assert store.consume_attempt(s["session_id"], s["nonce"], "v", binding=("other", "hash"))[1]["reason_code"] == \
        "SESSION_BINDING_MISMATCH"
    assert store.consume_attempt(s["session_id"], s["nonce"], "v", binding=("kyc", "other"))[1]["reason_code"] == \
        "SESSION_BINDING_MISMATCH"
    sess, err = store.consume_attempt(s["session_id"], s["nonce"], "v", binding=("kyc", "hash"))
    assert err is None and sess.kyc_session_id == "kyc"
