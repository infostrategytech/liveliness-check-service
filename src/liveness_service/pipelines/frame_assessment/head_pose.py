"""Head pose from MediaPipe's facial transformation matrix.

estimate_pose returns raw Euler angles in MediaPipe camera coordinates (R = Rz(roll) Ry(yaw) Rx(pitch)).
challenge_pose converts them to the convention the challenges use:
  yaw   < 0 when the user turns to their own left,  > 0 to their own right
  pitch > 0 when the user looks up,                  < 0 when they look down
Checked on rendered 3D head turns (see tests/unit/test_head_pose.py). JS twin: web/js/rules.js.
"""
import numpy as np


def _rotation(matrix) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        raise ValueError('Invalid facial transformation matrix')
    r = m[:3, :3]
    norms = np.linalg.norm(r, axis=0)
    if norms.min() < 1e-8 or np.linalg.det(r) <= 0:
        raise ValueError('Degenerate facial transformation matrix')
    return r / norms  # MediaPipe's matrix is a uniformly scaled rotation; normalising columns removes the scale


def estimate_pose(matrix):
    """Raw Euler angles in degrees, MediaPipe camera coordinates."""
    r = _rotation(matrix)
    cy = float(np.hypot(r[0, 0], r[1, 0]))
    yaw = np.arctan2(-r[2, 0], cy)
    if cy > 1e-6:
        pitch = np.arctan2(r[2, 1], r[2, 2])
        roll = np.arctan2(r[1, 0], r[0, 0])
    else:
        pitch = np.arctan2(-r[1, 2], r[1, 1])
        roll = 0.0
    return dict(zip(('yaw', 'pitch', 'roll'), (round(float(v), 2) for v in np.degrees([yaw, pitch, roll])), strict=True))


def challenge_pose(raw: dict) -> dict:
    """Raw pose to the challenge convention (own-left turn negative, looking up positive)."""
    return {"yaw": -float(raw["yaw"]), "pitch": -float(raw["pitch"]), "roll": float(raw.get("roll", 0.0))}
