"""Head pose: camera-agnostic 3D landmark Procrustes, SO(3) relative tracking, and matrix fallback."""
import pathlib

import cv2
import numpy as np
import pytest
from PIL import Image

from liveness_service.pipelines.frame_assessment.head_pose import (
    RIGID_CANONICAL_POINTS,
    average_quaternions,
    challenge_pose,
    estimate_pose,
    estimate_pose_from_landmarks,
    estimate_pose_with_quaternion,
    relative_challenge_pose,
)
from tests.conftest import requires_models
from tests.parity.generate_cases import pose_matrix


def _synthetic_landmarks(yaw, pitch, roll, w=1280, h=720, cx=0.5, cy=0.5, scale=15.0):
    max_id = max(i for i, _ in RIGID_CANONICAL_POINTS) + 1
    pts = [{"x": 0.5, "y": 0.5, "z": 0.0} for _ in range(max_id)]
    rmat = pose_matrix(yaw, pitch, roll, 1.0, [0, 0, 0])[:3, :3]
    for idx, pt in RIGID_CANONICAL_POINTS:
        rot = rmat @ np.array(pt, dtype=np.float64) * scale
        pts[idx] = {"x": cx + float(rot[0]) / w, "y": cy - float(rot[1]) / h, "z": -float(rot[2]) / w}
    return pts


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (20, 0, 0), (-15, 10, 5), (5, -25, -10), (35, 20, 15)])
def test_angles_recovered_through_scale_and_translation(yaw, pitch, roll):
    pose = estimate_pose(pose_matrix(yaw, pitch, roll, 1.17, [3, -2, -45]))
    assert pose["yaw"] == pytest.approx(yaw, abs=0.02)
    assert pose["pitch"] == pytest.approx(pitch, abs=0.02)
    assert pose["roll"] == pytest.approx(roll, abs=0.02)


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (20, 0, 0), (-15, 10, 5), (5, -25, -10), (35, 20, 15)])
@pytest.mark.parametrize("w,h,cx,cy,scale", [
    (1280, 720, 0.5, 0.5, 15.0),
    (720, 1280, 0.5, 0.5, 12.0),
    (960, 720, 0.28, 0.65, 9.0),
    (720, 720, 0.72, 0.35, 22.0),
])
def test_landmark_pose_is_camera_aspect_scale_and_position_invariant(yaw, pitch, roll, w, h, cx, cy, scale):
    pts = _synthetic_landmarks(yaw, pitch, roll, w=w, h=h, cx=cx, cy=cy, scale=scale)
    pose = estimate_pose_from_landmarks(pts, w, h)
    assert pose["yaw"] == pytest.approx(yaw, abs=0.02)
    assert pose["pitch"] == pytest.approx(pitch, abs=0.02)
    assert pose["roll"] == pytest.approx(roll, abs=0.02)


def test_landmark_pose_ignores_lower_face_and_eyelid_expressions():
    base = _synthetic_landmarks(-12.0, 8.0, 4.0)
    perturbed = [dict(p) for p in base]
    # Simulate wide open mouth, big smile, and blink on non-rigid landmarks.
    for idx in (13, 14, 61, 152, 159, 145, 291, 386, 374):
        perturbed[idx]["y"] += 0.15
        perturbed[idx]["z"] -= 0.08
    assert estimate_pose_from_landmarks(perturbed, 1280, 720) == estimate_pose_from_landmarks(base, 1280, 720)


def test_so3_relative_pose_eliminates_tilted_camera_coupling():
    # Low-held, rolled phone baseline: raw pitch=+25 (challenge -25), roll=+20, yaw=-5 (challenge +5).
    r_base = pose_matrix(-5.0, 25.0, 20.0, 1.0, [0, 0, 0])[:3, :3]
    r_turn = r_base @ pose_matrix(15.0, 0.0, 0.0, 1.0, [0, 0, 0])[:3, :3]   # user turns 15 deg own-left
    r_up = r_base @ pose_matrix(0.0, -12.0, 0.0, 1.0, [0, 0, 0])[:3, :3]    # user looks 12 deg up

    def q_for(rmat):
        max_id = max(i for i, _ in RIGID_CANONICAL_POINTS) + 1
        pts = [{"x": 0.5, "y": 0.5, "z": 0.0} for _ in range(max_id)]
        for idx, pt in RIGID_CANONICAL_POINTS:
            rot = rmat @ np.array(pt, dtype=np.float64) * 15.0
            pts[idx] = {"x": 0.5 + float(rot[0]) / 1280, "y": 0.5 - float(rot[1]) / 720, "z": -float(rot[2]) / 1280}
        return estimate_pose_with_quaternion(pts, 1280, 720)[1]

    q_base = average_quaternions([q_for(r_base), q_for(r_base), q_for(r_base)])
    rel_turn = relative_challenge_pose(q_base, q_for(r_turn))
    rel_up = relative_challenge_pose(q_base, q_for(r_up))
    assert rel_turn["yaw"] == pytest.approx(-15.0, abs=0.05)
    assert rel_turn["pitch"] == pytest.approx(0.0, abs=0.05)
    assert rel_up["pitch"] == pytest.approx(12.0, abs=0.05)
    assert rel_up["yaw"] == pytest.approx(0.0, abs=0.05)


def test_bad_matrices_and_landmarks_refused():
    with pytest.raises(ValueError):
        estimate_pose(np.zeros((4, 4)))
    with pytest.raises(ValueError):
        estimate_pose(np.full((4, 4), np.nan))
    with pytest.raises(ValueError):
        estimate_pose_from_landmarks([], 640, 480)
    with pytest.raises(ValueError):
        estimate_pose_from_landmarks([{"x": 0.5, "y": 0.5, "z": 0.0}] * 468, 640, 480)


def test_challenge_convention_flips_mediapipe_signs():
    assert challenge_pose({"yaw": 11.0, "pitch": -12.0, "roll": 2.0}) == {"yaw": -11.0, "pitch": 12.0, "roll": 2.0}


def _sample_portrait_rgb():
    matplotlib = pytest.importorskip("matplotlib")
    sample = pathlib.Path(matplotlib.__file__).parent / "mpl-data" / "sample_data" / "grace_hopper.jpg"
    if not sample.is_file():
        pytest.skip("sample portrait unavailable")
    return np.array(Image.open(sample).convert("RGB"))


@requires_models("face_landmarker")
def test_real_landmarker_pose_is_invariant_to_offcenter_and_aspect_ratio(real_container):
    face = _sample_portrait_rgb()
    fh, fw = face.shape[:2]
    lm = real_container.face_landmarker

    def measure(H, W, cx=0.5, cy=0.5):
        canvas = np.full((H, W, 3), 80, np.uint8)
        y0, x0 = int(cy * H - fh / 2), int(cx * W - fw / 2)
        sy0, sx0 = max(0, -y0), max(0, -x0)
        dy0, dx0 = max(0, y0), max(0, x0)
        dy1, dx1 = min(H, y0 + fh), min(W, x0 + fw)
        canvas[dy0:dy1, dx0:dx1] = face[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
        res = lm.extract(canvas)
        assert res.face_landmarks
        return challenge_pose(estimate_pose_from_landmarks(res.face_landmarks[0], W, H))

    center = measure(720, 1280, 0.5, 0.5)
    left = measure(720, 1280, 0.30, 0.5)
    right = measure(720, 1280, 0.70, 0.5)
    portrait = measure(1280, 720, 0.5, 0.5)

    # Off-center framing and landscape/portrait aspect ratio stay within ~2.5 deg (matrix swung ~13 deg).
    assert abs(left["yaw"] - right["yaw"]) < 2.5
    assert abs(center["yaw"] - portrait["yaw"]) < 2.5
    assert abs(center["pitch"] - portrait["pitch"]) < 2.5


@requires_models("face_landmarker")
def test_rendered_head_turns_have_the_right_sign(real_container):
    """Render real 3D head turns via OpenCV piecewise affine warp and verify sign & magnitude."""
    face = _sample_portrait_rgb()
    h, w = 720, 1280
    img = np.full((h, w, 3), 80, np.uint8)
    fh, fw = face.shape[:2]
    img[(h - fh) // 2:(h + fh) // 2, (w - fw) // 2:(w + fw) // 2] = face
    lm = real_container.face_landmarker
    pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lm.extract(img).face_landmarks[0]], dtype=np.float64)
    c0 = pts.mean(0)
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    src_all = np.vstack([pts[:, :2], corners])
    subdiv = cv2.Subdiv2D((0, 0, w, h))
    for pt in src_all:
        subdiv.insert((float(np.clip(pt[0], 0, w - 1)), float(np.clip(pt[1], 0, h - 1))))
    tris = []
    for t in subdiv.getTriangleList():
        tp = np.array([[t[0], t[1]], [t[2], t[3]], [t[4], t[5]]])
        if np.any(tp[:, 0] < -1) or np.any(tp[:, 0] > w) or np.any(tp[:, 1] < -1) or np.any(tp[:, 1] > h):
            continue
        idxs = [int(np.argmin(np.sum((src_all - p) ** 2, axis=1))) for p in tp]
        if len(set(idxs)) == 3:
            tris.append(idxs)

    def read(own_left_deg=0.0, up_deg=0.0):
        t, f = np.radians([own_left_deg, up_deg])
        q = pts - c0
        x = q[:, 0] * np.cos(t) - q[:, 2] * np.sin(t)
        z = q[:, 0] * np.sin(t) + q[:, 2] * np.cos(t)
        y = q[:, 1] * np.cos(f) + z * np.sin(f)
        dst_all = np.vstack([np.stack([x, y], 1) + c0[:2], corners])
        out = np.full_like(img, 80)
        for s in tris:
            t_dst, t_src = dst_all[s].astype(np.float32), src_all[s].astype(np.float32)
            xd, yd, wd, hd = cv2.boundingRect(t_dst)
            xs, ys, ws, hs = cv2.boundingRect(t_src)
            if min(wd, hd, ws, hs) <= 0 or xd < 0 or yd < 0 or xd + wd > w or yd + hd > h or xs < 0 or ys < 0 or xs + ws > w or ys + hs > h:
                continue
            mat = cv2.getAffineTransform(t_src - np.array([xs, ys], np.float32), t_dst - np.array([xd, yd], np.float32))
            warped = cv2.warpAffine(img[ys:ys + hs, xs:xs + ws], mat, (wd, hd), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            mask = np.zeros((hd, wd), dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.int32(t_dst - np.array([xd, yd], np.float32)), 255)
            roi = out[yd:yd + hd, xd:xd + wd]
            roi[mask > 0] = warped[mask > 0]
        res = lm.extract(out)
        return challenge_pose(estimate_pose_from_landmarks(res.face_landmarks[0], w, h))

    base = read()
    assert read(own_left_deg=20)["yaw"] - base["yaw"] < -10     # own left: negative, TURN_LEFT
    assert read(own_left_deg=-20)["yaw"] - base["yaw"] > 10     # own right: positive, TURN_RIGHT
    assert read(up_deg=15)["pitch"] - base["pitch"] > 9         # looking up: positive, NOD_UP
    assert read(up_deg=-15)["pitch"] - base["pitch"] < -9


