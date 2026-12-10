"""Mobile capture endpoint with fake models behind the real PassiveLivenessPipeline."""
import hashlib
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from demos.test_capture_api import metadata_for
from PIL import Image

from liveness_service.core.types import FaceBox
from liveness_service.inference.face_detector import DetectedFace
from liveness_service.pipelines.frame_assessment.assessor import FrameAssessor
from liveness_service.pipelines.liveness import PassiveLivenessPipeline
from liveness_service.pipelines.liveness.evidence import ChallengeEvidenceError, ServerEvidenceBuilder


@pytest.fixture
def ctx(make_client):
    buf = io.BytesIO()
    Image.new("RGB", (320, 320), "gray").save(buf, "JPEG")
    frame, occ, pad, manager = Mock(), Mock(), Mock(), Mock()
    frame.analyze.return_value = {"status": "OK", "face": {"box": {"x": 60, "y": 60, "width": 180, "height": 180}}}
    occ.analyze_frame.return_value = {"status": "OK"}
    pad.evaluate_frame.return_value = {"band": "GENUINE", "model_version": "mock", "live_score": 0.9}
    pad.model_version = "mock"
    manager.create_session.return_value = {"session_id": "mock-session"}
    pipeline = PassiveLivenessPipeline(occ, pad, manager, frame, num_challenges=3)
    client, container = make_client(passive_liveness=pipeline, challenge_manager=manager)
    return client, buf.getvalue(), frame, occ, pad, container


def post(ctx, **changes):
    client, data, *_ = ctx
    metadata = metadata_for(data)
    metadata.update(changes)
    return client.post("/v1/liveness/captures", data={"metadata": json.dumps(metadata)},
                       files={"neutral_frame": ("test.jpg", data, "image/jpeg")})


def test_hash_mismatch(ctx):
    assert post(ctx, frame_sha256=["bad"]).status_code == 400
    ctx[2].analyze.assert_not_called()


def test_challenge_package_needs_nonce_and_evidence(ctx):
    assert post(ctx, challenge_id="liv_1").status_code == 422


def challenge_post(client, data, frames, evidence, **meta_changes):
    meta = metadata_for(data)
    meta.update({"challenge_id": "liv_1", "challenge_nonce": "n1", "challenge_evidence": evidence,
                 "frame_sha256": [hashlib.sha256(b).hexdigest() for b in [data, *frames]], **meta_changes})
    files = [("neutral_frame", ("n.jpg", data, "image/jpeg"))] + \
        [("step_frames", (f"s{i}.jpg", f, "image/jpeg")) for i, f in enumerate(frames)]
    return client.post("/v1/liveness/captures", data={"metadata": json.dumps(meta)}, files=files)


def test_server_derived_package_is_measured_verified_and_stored(ctx):
    from liveness_service.pipelines.liveness.evidence import DerivedEvidence

    client, data, *_, container = ctx
    manager = container.challenge_manager
    manager.challenges_for.return_value = ["SMILE"]
    manager.cached_steps.return_value = {}
    manager.verify_submission.return_value = {"status": "SUCCESSFUL", "reason_code": "STEP_UP_LIVE_VERIFIED"}
    frames = [data + bytes([i]) for i in range(4)]
    builder = Mock()
    builder.build.return_value = DerivedEvidence([frames[2]], {"steps": []}, {}, [])
    container.liveness_service.evidence_builder = builder
    r = challenge_post(client, data, frames, {"groups": [[0, 100, 200, 300]]})
    body = r.json()
    assert r.status_code == 200 and body["stage"] == "challenge" and body["capture_ref"].startswith("local://")
    neutral, groups, codes, _cached = builder.build.call_args.args
    assert neutral == data and codes == ["SMILE"] and [t for t, _ in groups[0]] == [0, 100, 200, 300]
    kw = manager.verify_submission.call_args.kwargs
    assert kw["trace_source"] == "server" and kw["step_frames_bytes"] == [frames[2]]
    assert kw["binding"] == (meta_kyc(r), hashlib.sha256(data).hexdigest())


def meta_kyc(response):
    return response.json()["kyc_session_id"]


def test_evidence_failure_counts_an_attempt(ctx):
    from liveness_service.pipelines.liveness.evidence import ChallengeEvidenceError

    client, data, *_, container = ctx
    manager = container.challenge_manager
    manager.challenges_for.return_value = ["SMILE"]
    manager.reject_evidence.return_value = {"status": "RETRY_ALLOWED", "reason_code": "CHALLENGE_NOT_HELD"}
    builder = Mock()
    builder.build.side_effect = ChallengeEvidenceError("CHALLENGE_NOT_HELD", "Could not confirm 'Smile'")
    container.liveness_service.evidence_builder = builder
    frames = [data + bytes([i]) for i in range(3)]
    body = challenge_post(client, data, frames, {"groups": [[0, 100, 200]]}).json()
    assert body["reason_code"] == "CHALLENGE_NOT_HELD"
    assert manager.reject_evidence.call_args.args[2] == "CHALLENGE_NOT_HELD"


@pytest.mark.parametrize("groups,n_frames", [([[0, 100, 200]], 4), ([[0, 100]], 2), ([[0, 200, 100]], 3),
                                             ([[0, 100, 200], [0, 100, 200]], 6)])
def test_bad_groups_rejected(ctx, groups, n_frames):
    client, data, *_, container = ctx
    container.challenge_manager.challenges_for.return_value = ["SMILE"]
    frames = [data + bytes([i]) for i in range(n_frames)]
    assert challenge_post(client, data, frames, {"groups": groups}).status_code == 400


def test_client_traces_refused_unless_allowed(ctx):
    client, data, *_ = ctx
    step = data + b"\x00"
    legacy = {"neutral_box": {"x": 1, "y": 1, "width": 5, "height": 5}, "step_boxes": [None],
              "steps": [{"code": "BLINK", "trace": []}]}
    assert challenge_post(client, data, [step], legacy).status_code == 422


def test_client_traces_when_allowed(make_client, test_settings):
    test_settings.LIVENESS_ALLOW_CLIENT_TRACES = True
    manager = Mock()
    manager.verify_submission.return_value = {"status": "SUCCESSFUL", "reason_code": "STEP_UP_LIVE_VERIFIED"}
    client, _ = make_client(challenge_manager=manager, passive_liveness=Mock())
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "gray").save(buf, "JPEG")
    data = buf.getvalue()
    legacy = {"step_boxes": [None], "steps": [{"code": "BLINK", "trace": []}]}
    r = challenge_post(client, data, [data + b"\x00"], legacy)
    assert r.status_code == 200 and manager.verify_submission.call_args.kwargs["trace_source"] == "client"


def test_too_many_frames_rejected(make_client, test_settings):
    test_settings.LIVENESS_MAX_CHALLENGE_FRAMES = 3
    client, _ = make_client(challenge_manager=Mock(), passive_liveness=Mock())
    frames = [bytes([i]) * 10 for i in range(4)]
    r = challenge_post(client, b"n" * 10, frames, {"groups": [[0, 1, 2, 3]]})
    assert r.status_code == 413


def test_step_up_session_is_bound_to_kyc_session_and_frame(ctx):
    client, data, *_, container = ctx
    ctx[4].evaluate_frame.return_value = {"band": "INCONCLUSIVE", "model_version": "mock"}
    body = post(ctx).json()
    assert body["status"] == "STEP_UP_REQUIRED"
    container.challenge_manager.bind_session.assert_called_once_with(
        "mock-session", body["kyc_session_id"], hashlib.sha256(data).hexdigest())


def test_step_frames_without_challenge_rejected(ctx):
    client, data, *_ = ctx
    meta = metadata_for(data)
    r = client.post("/v1/liveness/captures", data={"metadata": json.dumps(meta)},
                    files=[("neutral_frame", ("n.jpg", data, "image/jpeg")), ("step_frames", ("s.jpg", data, "image/jpeg"))])
    assert r.status_code == 400


def test_no_face_stops_pipeline(ctx):
    ctx[2].analyze.return_value = {"status": "RECAPTURE", "reason_code": "NO_FACE", "instruction": "Show your face"}
    r = post(ctx)
    assert r.status_code == 200 and r.json()["reason_code"] == "NO_FACE"
    ctx[3].analyze_frame.assert_not_called()
    ctx[4].evaluate_frame.assert_not_called()


@pytest.mark.parametrize("band,status", [("GENUINE", "SUCCESSFUL"), ("SUSPECTED_SPOOF", "FAILED"),
                                         ("INCONCLUSIVE", "STEP_UP_REQUIRED")])
def test_pad_decisions(ctx, band, status):
    ctx[4].evaluate_frame.return_value = {"band": band, "model_version": "mock"}
    body = post(ctx).json()
    assert body["status"] == status
    for service, method in [(ctx[3], "analyze_frame"), (ctx[4], "evaluate_frame")]:
        box = getattr(service, method).call_args.kwargs["face_box"]
        assert (box.x, box.y, box.width, box.height) == (60, 60, 180, 180)


def test_successful_capture_is_stored_for_face_match(ctx):
    body = post(ctx).json()
    ref = body["capture_ref"]
    assert ref.startswith("local://")
    container = ctx[5]
    assert container.capture_store.get(ref, body["verified_selfie_sha256"]) == ctx[1]


def test_occlusion_stops_pad(ctx):
    ctx[3].analyze_frame.return_value = {"status": "RECAPTURE", "reason_code": "OCCLUDED", "instruction": "Uncover"}
    assert post(ctx).json()["status"] == "RECAPTURE"
    ctx[4].evaluate_frame.assert_not_called()


def test_random_step_up_challenges_a_genuine_pass(make_client):
    occ, pad, manager = Mock(), Mock(), Mock()
    occ.analyze_frame.return_value = {"status": "OK"}
    pad.evaluate_frame.return_value = {"band": "GENUINE", "model_version": "mock", "live_score": 0.99}
    manager.create_session.return_value = {"session_id": "s1", "challenges": []}
    always = PassiveLivenessPipeline(occ, pad, manager, Mock(), step_up_rate=1.0, rng=lambda: 0.99)
    sampled = PassiveLivenessPipeline(occ, pad, manager, Mock(), step_up_rate=0.2, rng=lambda: 0.1)
    never = PassiveLivenessPipeline(occ, pad, manager, Mock(), step_up_rate=0.0, rng=lambda: 0.0)
    assert always.verify(b"x", None)["reason_code"] == "ACTIVE_CHALLENGE_REQUIRED"
    assert sampled.verify(b"x", None)["reason_code"] == "RANDOM_STEP_UP"
    assert never.verify(b"x", None)["status"] == "SUCCESSFUL"


def test_demo_guidance_runs_state_machine(make_client, test_settings):
    test_settings.ENABLE_DEMO_ENDPOINTS = True
    assessor = Mock()
    assessor.analyze.return_value = {
        "status": "OK", "reason_code": "OK", "instruction": "ok", "face_count": 1,
        "image": {"width": 64, "height": 64}, "face": {"box": {"x": 1, "y": 1, "width": 9, "height": 9}},
        "head_pose": {"yaw": 0, "pitch": 0, "roll": 0},
        "landmarks": {"points": [], "blendshapes": {"mouthSmileLeft": .7, "mouthSmileRight": .7, "eyeBlinkLeft": 0,
                                                    "eyeBlinkRight": 0, "jawOpen": 0}}}
    client, _ = make_client(frame_assessor=assessor)
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "gray").save(buf, "JPEG")
    history = [{"t_ms": t, "face_count": 1, "smile": .1} for t in (0, 100, 200)]
    r = client.post("/api/demo/liveness/guidance", files={"frame": ("f.jpg", buf.getvalue(), "image/jpeg")},
                    data={"code": "SMILE", "trace": json.dumps(history), "t_ms": "300"})
    body = r.json()
    assert r.status_code == 200 and body["movement"]["smile"] == .7
    assert body["challenge_diagnostics"]["phase"] == "HOLD_TARGET" and "points" not in body["face_assessment"]["landmarks"]


@pytest.mark.parametrize("code,camera_yaw", [("TURN_LEFT", 21.0), ("TURN_RIGHT", -21.0)])
def test_head_turn_guidance_and_evidence_accept_full_off_center_face(
    make_client, test_settings, monkeypatch, code, camera_yaw
):
    test_settings.ENABLE_DEMO_ENDPOINTS = True
    detector, landmarker = Mock(), Mock()
    assessor = FrameAssessor(detector, landmarker)
    monkeypatch.setattr(
        "liveness_service.pipelines.frame_assessment.assessor.assess_quality",
        lambda *_: {"suitable": True},
    )
    client, _ = make_client(frame_assessor=assessor)
    neutral_times = (0, 50, 100, 150)
    hold_times = (250, 400, 550)
    neutral_box = FaceBox(220, 140, 200, 200)
    # 18.75% horizontal and vertical drift. The centered-selfie limit is 15%.
    turned_box = FaceBox(340 if code == "TURN_LEFT" else 100, 230, 200, 200)
    face_boxes = {}
    rotations = {}
    detector.detect.side_effect = lambda rgb: [DetectedFace(face_boxes[int(rgb[0, 0, 0])], 0.99)]
    landmarker.extract.side_effect = lambda rgb: SimpleNamespace(
        face_landmarks=[[]], face_blendshapes=[], facial_transformation_matrixes=[rotations[int(rgb[0, 0, 0])]],
    )

    def png(marker):
        buffer = io.BytesIO()
        Image.new("RGB", (640, 480), (marker, 100, 100)).save(buffer, "PNG")
        return buffer.getvalue()

    def guidance(frame, code, t_ms=0, trace=()):
        response = client.post(
            "/api/demo/liveness/guidance",
            files={"frame": ("frame.png", frame, "image/png")},
            data={"code": code, "t_ms": t_ms, "trace": json.dumps(trace)},
        )
        assert response.status_code == 200
        return response.json()

    frames = []
    trace = []
    for marker, t_ms in enumerate((*neutral_times, *hold_times, 650)):
        at_target = t_ms in hold_times
        face_boxes[marker] = turned_box if at_target else neutral_box
        angle = np.deg2rad(camera_yaw if at_target else 0)
        rotations[marker] = np.array([
            [np.cos(angle), 0, np.sin(angle), 0],
            [0, 1, 0, 0],
            [-np.sin(angle), 0, np.cos(angle), 0],
            [0, 0, 0, 1],
        ])
        frame = png(marker)
        body = guidance(frame, code, t_ms, trace)
        assert body["movement_complete"] is (t_ms == 650)
        trace.append({"t_ms": t_ms, **body["movement"]})
        frames.append((t_ms, frame))

        if t_ms == 100:
            assert body["challenge_diagnostics"]["phase"] == "CALIBRATE_NEUTRAL"
        elif t_ms == 550:
            assert body["challenge_diagnostics"]["phase"] == "RETURN_TO_NEUTRAL"

    def burst(group, history=()):
        response = client.post(
            "/api/demo/liveness/turn-guidance",
            files=[("frames", ("frame.png", img, "image/png")) for _, img in group],
            data={"code": code, "timestamps": [str(t) for t, _ in group], "trace": json.dumps(history)},
        )
        assert response.status_code == 200
        return response.json()["frames"]

    first_batch = burst(frames[:4])
    assert first_batch[-1]["challenge_diagnostics"]["phase"] == "WAIT_FOR_MOVEMENT"
    next_batch = burst(frames[4:], trace[:4])
    assert next_batch[-2]["challenge_diagnostics"]["phase"] == "RETURN_TO_NEUTRAL"
    assert next_batch[-1]["movement_complete"]

    # True camera gaps still fail even if the frames arrive in a single upload.
    gapped = [(t + 1100, img) for t, img in frames[4:]]
    assert burst(gapped, trace[:4])[0]["reason_code"] == "FRAME_GAP_TOO_LARGE"
    assert not burst([(t * 22, img) for t, img in frames[:4]])[-1]["movement_complete"]

    turn_frame = frames[len(neutral_times)][1]
    assert guidance(turn_frame, "OPEN_MOUTH")["reason_code"] == "FACE_NOT_CENTERED"
    assert guidance(turn_frame, "")["face_assessment"]["reason_code"] == "FACE_NOT_CENTERED"
    face_boxes[100] = FaceBox(5, 140, 200, 200)
    assert guidance(png(100), code)["reason_code"] == "FACE_OUT_OF_FRAME"
    face_boxes[101] = FaceBox(375, 140, 200, 200)
    assert guidance(png(101), code)["reason_code"] == "FACE_NOT_CENTERED"

    builder = ServerEvidenceBuilder(assessor)
    derived = builder.build(frames[0][1], [frames], [code])
    assert derived.step_frames == [turn_frame]
    assert derived.diagnostics[0]["skipped"] == 0
    assert derived.diagnostics[0]["reason"] == "STEP_VERIFIED"
    with pytest.raises(ChallengeEvidenceError) as exc:
        builder.build(turn_frame, [frames], [code])
    assert exc.value.reason == "NEUTRAL_FRAME_UNSUITABLE"


def test_demo_guidance_hidden_by_default(make_client):
    client, _ = make_client(frame_assessor=Mock())
    assert client.post("/api/demo/liveness/guidance", files={"frame": ("f.jpg", b"x", "image/jpeg")}).status_code == 404


def test_streamed_steps_then_final_package_with_empty_groups(make_client):
    """Real session store: steps are measured as they arrive, the final package only carries the neutral frame."""
    from liveness_service.pipelines.liveness.challenge_manager import LivenessChallengeManager
    from liveness_service.pipelines.liveness.evidence import ChallengeEvidenceError, DerivedEvidence, StepEvidence

    manager = LivenessChallengeManager(num_challenges=2)
    session = manager.create_session()
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "gray").save(buf, "JPEG")
    data = buf.getvalue()
    manager.bind_session(session["session_id"], "kyc_1", hashlib.sha256(data).hexdigest())

    builder = Mock()
    attempts = {"n": 0}

    def measure(idx, code, group):
        attempts["n"] += 1
        if idx == 1 and attempts["n"] == 2:
            raise ChallengeEvidenceError("CHALLENGE_NOT_HELD", "Could not confirm 'Smile'")
        return StepEvidence(group[-1][1], {"x": 1, "y": 1, "width": 9, "height": 9}, [], {"frames_read": len(group)})

    builder.measure_step.side_effect = measure
    builder.build.return_value = DerivedEvidence([b"a", b"b"], {"steps": []}, {}, [])
    client, container = make_client(challenge_manager=manager, passive_liveness=Mock())
    container.liveness_service.evidence_builder = builder
    container.liveness_service.challenge_manager.verify_submission = Mock(
        return_value={"status": "SUCCESSFUL", "reason_code": "STEP_UP_LIVE_VERIFIED"})

    def step(idx, frames, nonce=session["nonce"], kyc="kyc_1"):
        meta = metadata_for(data)
        meta.update(kyc_session_id=kyc, challenge_id=session["session_id"], challenge_nonce=nonce,
                    challenge_evidence={"groups": [[0, 100, 200]], "step_index": idx},
                    frame_sha256=[hashlib.sha256(data).hexdigest()] + [hashlib.sha256(f).hexdigest() for f in frames])
        files = [("step_frames", (f"s{i}.jpg", f, "image/jpeg")) for i, f in enumerate(frames)]
        return client.post("/v1/liveness/captures", data={"metadata": json.dumps(meta)}, files=files).json()

    frames = [data + bytes([i]) for i in range(3)]
    assert step(0, frames)["status"] == "STEP_ACCEPTED"
    retry = step(1, frames)
    assert retry["status"] == "STEP_RETRY" and retry["reason_code"] == "CHALLENGE_NOT_HELD"
    assert step(1, frames)["status"] == "STEP_ACCEPTED"
    assert step(0, frames, kyc="someone_else")["reason_code"] == "SESSION_BINDING_MISMATCH"
    assert step(0, frames, nonce="wrong")["reason_code"] == "NONCE_REPLAYED"

    final = challenge_post(client, data, [], {"groups": [[], []]}, kyc_session_id="kyc_1",
                           challenge_id=session["session_id"], challenge_nonce=session["nonce"])
    assert final.status_code == 200 and final.json()["status"] == "SUCCESSFUL"
    _neutral, groups, _codes, cached = builder.build.call_args.args
    assert groups == [None, None] and set(cached) == {0, 1}
