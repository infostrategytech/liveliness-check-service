"""Head pose: angle recovery and the challenge sign convention (own-left turn negative, looking up positive)."""
import numpy as np
import pytest

from liveness_service.pipelines.frame_assessment.head_pose import challenge_pose, estimate_pose
from tests.conftest import requires_models
from tests.parity.generate_cases import pose_matrix


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (20, 0, 0), (-15, 10, 5), (5, -25, -10), (35, 20, 15)])
def test_angles_recovered_through_scale_and_translation(yaw, pitch, roll):
    pose = estimate_pose(pose_matrix(yaw, pitch, roll, 1.17, [3, -2, -45]))
    assert pose["yaw"] == pytest.approx(yaw, abs=0.02)
    assert pose["pitch"] == pytest.approx(pitch, abs=0.02)
    assert pose["roll"] == pytest.approx(roll, abs=0.02)


def test_bad_matrices_refused():
    with pytest.raises(ValueError):
        estimate_pose(np.zeros((4, 4)))
    with pytest.raises(ValueError):
        estimate_pose(np.full((4, 4), np.nan))


def test_challenge_convention_flips_mediapipe_signs():
    assert challenge_pose({"yaw": 11.0, "pitch": -12.0, "roll": 2.0}) == {"yaw": -11.0, "pitch": 12.0, "roll": 2.0}


@requires_models("face_landmarker")
def test_rendered_head_turns_have_the_right_sign(real_container):
    """Render real 3D head turns (face mesh re-projected and texture-warped) and check what the service reads."""
    pytest.importorskip("skimage")
    from skimage import data
    from skimage.transform import PiecewiseAffineTransform, resize, warp

    face = (resize(data.astronaut()[0:300, 100:400], (600, 600)) * 255).astype(np.uint8)
    img = np.full((720, 1280, 3), 80, np.uint8)
    img[60:660, 340:940] = face
    h, w = img.shape[:2]
    lm = real_container.face_landmarker
    pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lm.extract(img).face_landmarks[0]])
    c0 = pts.mean(0)

    def read(own_left_deg=0.0, up_deg=0.0):
        t, f = np.radians([own_left_deg, up_deg])
        q = pts - c0
        x = q[:, 0] * np.cos(t) - q[:, 2] * np.sin(t)
        z = q[:, 0] * np.sin(t) + q[:, 2] * np.cos(t)
        y = q[:, 1] * np.cos(f) + z * np.sin(f)
        dst = np.stack([x, y], 1) + c0[:2]
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)
        src, tgt = np.vstack([dst, corners]), np.vstack([pts[:, :2], corners])
        if hasattr(PiecewiseAffineTransform, "from_estimate"):
            tf = PiecewiseAffineTransform.from_estimate(src, tgt)
        else:
            tf = PiecewiseAffineTransform()
            tf.estimate(src, tgt)
        out = np.ascontiguousarray(warp(img, tf, output_shape=(h, w), preserve_range=True).astype(np.uint8))
        return challenge_pose(estimate_pose(lm.extract(out).facial_transformation_matrixes[0]))

    base = read()
    assert read(own_left_deg=20)["yaw"] - base["yaw"] < -10     # own left: negative, TURN_LEFT
    assert read(own_left_deg=-20)["yaw"] - base["yaw"] > 10     # own right: positive, TURN_RIGHT
    assert read(up_deg=15)["pitch"] - base["pitch"] > 9         # looking up: positive, NOD_UP
    assert read(up_deg=-15)["pitch"] - base["pitch"] < -9


