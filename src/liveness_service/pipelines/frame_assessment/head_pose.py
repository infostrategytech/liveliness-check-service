"""Camera-agnostic 3D head pose estimation.

Two estimators share one coordinate convention (MediaPipe camera coordinates, R = Rz(roll) Ry(yaw) Rx(pitch)):
  * estimate_pose_from_landmarks: rigid upper-face 3D Procrustes (Horn's optimal unit-quaternion method) on
    MediaPipe's 478-point face mesh. Because landmarks are predicted in aligned face-crop coordinates, this is
    invariant to camera FOV, aspect ratio, resolution, off-center framing (no virtual-FOV parallax bias), and
    lower-face / eyelid expressions (smile, blink, jaw open).
  * estimate_pose: SVD-projected SO(3) Euler angles from MediaPipe's 4x4 facial transformation matrix (fallback).

challenge_pose converts raw angles to the convention challenges use:
  yaw   < 0 when the user turns to their own left,  > 0 to their own right
  pitch > 0 when the user looks up,                  < 0 when they look down

For active challenges, relative_challenge_pose computes the true 3D relative rotation R_rel = R_base^T R_curr
via unit quaternions, eliminating cross-axis yaw/pitch/roll coupling on low-held phones or tilted webcams.
JS twin: web/js/rules.js (parity-tested via tests/parity/rule_cases.json).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

# 36 symmetric rigid upper-face landmarks (forehead, glabella, nose bridge/tip/base, eye corners, temples,
# cheekbones) in MediaPipe canonical camera coordinates (+x right, +y up, +z toward camera, centered).
# Excludes chin, jaw, lips, mouth, and eyelids so expressions do not perturb head pose.
RIGID_CANONICAL_POINTS: tuple[tuple[int, tuple[float, float, float]], ...] = (
    (10, (0.0000, 6.1714, 1.5290)),
    (151, (0.0000, 4.4550, 2.0748)),
    (9, (0.0000, 2.7956, 2.4328)),
    (8, (0.0000, 1.9287, 2.3323)),
    (168, (0.0000, 1.1807, 2.2835)),
    (6, (0.0000, 0.3829, 2.8361)),
    (197, (0.0000, -0.3620, 3.3642)),
    (195, (0.0000, -1.0310, 3.8221)),
    (5, (0.0000, -1.7247, 4.2904)),
    (4, (0.0000, -2.5535, 4.6341)),
    (1, (0.0000, -3.2172, 4.5231)),
    (2, (0.0000, -4.1794, 3.1058)),
    (33, (-4.4459, 0.5736, 0.2209)),
    (263, (4.4459, 0.5736, 0.2209)),
    (133, (-1.8564, 0.4949, 0.8054)),
    (362, (1.8564, 0.4949, 0.8054)),
    (234, (-7.6642, -1.4172, -5.3884)),
    (454, (7.6642, -1.4172, -5.3884)),
    (127, (-7.7431, 0.2746, -4.9577)),
    (356, (7.7431, 0.2746, -4.9577)),
    (162, (-7.5558, 2.0164, -3.9444)),
    (389, (7.5558, 2.0164, -3.9444)),
    (54, (-6.2793, 4.5251, -1.5267)),
    (284, (6.2793, 4.5251, -1.5267)),
    (103, (-5.1332, 5.3952, -0.2921)),
    (332, (5.1332, 5.3952, -0.2921)),
    (93, (-7.5422, -3.1397, -5.3838)),
    (323, (7.5422, -3.1397, -5.3838)),
    (129, (-1.7858, -3.0687, 1.8980)),
    (358, (1.7858, -3.0687, 1.8980)),
    (98, (-1.4056, -3.8046, 2.2886)),
    (327, (1.4056, -3.8046, 2.2886)),
    (116, (-6.4652, -1.1533, -1.2626)),
    (345, (6.4652, -1.1533, -1.2626)),
    (123, (-6.3381, -2.6197, -1.0713)),
    (352, (6.3381, -2.6197, -1.0713)),
)

_RIGID_IDS: tuple[int, ...] = tuple(i for i, _ in RIGID_CANONICAL_POINTS)
_CANONICAL_A: np.ndarray = np.array([pt for _, pt in RIGID_CANONICAL_POINTS], dtype=np.float64)
_CANONICAL_A -= _CANONICAL_A.mean(axis=0)
_MIN_LANDMARK_COUNT: int = max(_RIGID_IDS) + 1


def _rotation(matrix) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        raise ValueError('Invalid facial transformation matrix')
    r = m[:3, :3]
    norms = np.linalg.norm(r, axis=0)
    if norms.min() < 1e-8 or np.linalg.det(r) <= 0:
        raise ValueError('Degenerate facial transformation matrix')
    u, s, vt = np.linalg.svd(r)
    if s.min() < 1e-8:
        raise ValueError('Degenerate facial transformation matrix')
    return u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt


def rotation_to_euler(r: np.ndarray) -> dict[str, float]:
    """Extract raw Euler angles (degrees) from an SO(3) rotation matrix in MediaPipe camera coordinates."""
    cy = float(np.hypot(r[0, 0], r[1, 0]))
    yaw = np.arctan2(-r[2, 0], cy)
    if cy > 1e-6:
        pitch = np.arctan2(r[2, 1], r[2, 2])
        roll = np.arctan2(r[1, 0], r[0, 0])
    else:
        pitch = np.arctan2(-r[1, 2], r[1, 1])
        roll = 0.0
    return dict(zip(('yaw', 'pitch', 'roll'), (round(float(v), 2) for v in np.degrees([yaw, pitch, roll])), strict=True))


def estimate_pose(matrix) -> dict[str, float]:
    """Raw Euler angles in degrees, MediaPipe camera coordinates."""
    return rotation_to_euler(_rotation(matrix))


def challenge_pose(raw: dict) -> dict[str, float]:
    """Raw pose to the challenge convention (own-left turn negative, looking up positive)."""
    return {"yaw": -float(raw["yaw"]), "pitch": -float(raw["pitch"]), "roll": float(raw.get("roll", 0.0))}


def quaternion_to_rotation(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(n) or n < 1e-8:
        raise ValueError('Degenerate quaternion')
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def quaternion_conjugate(q: Sequence[float]) -> tuple[float, float, float, float]:
    return (float(q[0]), -float(q[1]), -float(q[2]), -float(q[3]))


def quaternion_multiply(q1: Sequence[float], q2: Sequence[float]) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = (float(v) for v in q1)
    w2, x2, y2, z2 = (float(v) for v in q2)
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def average_quaternions(quats: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Hemisphere-aligned chordal mean of unit quaternions on SO(3)."""
    if not quats:
        raise ValueError('Cannot average an empty quaternion sequence')
    ref = np.asarray(quats[0], dtype=np.float64)
    acc = np.zeros(4, dtype=np.float64)
    for q in quats:
        v = np.asarray(q, dtype=np.float64)
        n = float(np.linalg.norm(v))
        if not math.isfinite(n) or n < 1e-8:
            raise ValueError('Degenerate quaternion')
        v = v / n
        if float(np.dot(v, ref)) < 0.0:
            v = -v
        acc += v
    n = float(np.linalg.norm(acc))
    if not math.isfinite(n) or n < 1e-8:
        raise ValueError('Degenerate quaternion average')
    acc /= n
    if acc[0] < 0.0:
        acc = -acc
    return (float(acc[0]), float(acc[1]), float(acc[2]), float(acc[3]))


def _horn_quaternion(a_centered: np.ndarray, b_centered: np.ndarray) -> tuple[float, float, float, float]:
    """Horn's (1987) closed-form optimal SO(3) unit quaternion aligning a_centered -> b_centered."""
    s = a_centered.T @ b_centered
    sxx, sxy, sxz = s[0]
    syx, syy, syz = s[1]
    szx, szy, szz = s[2]
    k = np.array([
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ], dtype=np.float64)
    # 4x4 symmetric Jacobi eigensolver (matches the pure-JS implementation in web/js/rules.js).
    v = np.eye(4, dtype=np.float64)
    m = k.copy()
    for _ in range(30):
        p, q = 0, 1
        mx = abs(m[0, 1])
        for i in range(4):
            for j in range(i + 1, 4):
                val = abs(m[i, j])
                if val > mx:
                    mx, p, q = val, i, j
        if mx < 1e-12:
            break
        mpq = m[p, q]
        if abs(mpq) < 1e-15:
            continue
        tau = (m[q, q] - m[p, p]) / (2.0 * mpq)
        t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.hypot(1.0, tau))
        c = 1.0 / math.hypot(1.0, t)
        sn = t * c
        mpp, mqq = m[p, p], m[q, q]
        m[p, p] = mpp - t * mpq
        m[q, q] = mqq + t * mpq
        m[p, q] = m[q, p] = 0.0
        for r in range(4):
            if r != p and r != q:
                mrp, mrq = m[r, p], m[r, q]
                m[r, p] = m[p, r] = c * mrp - sn * mrq
                m[r, q] = m[q, r] = sn * mrp + c * mrq
        for r in range(4):
            vrp, vrq = v[r, p], v[r, q]
            v[r, p] = c * vrp - sn * vrq
            v[r, q] = sn * vrp + c * vrq
    best = int(np.argmax(np.diag(m)))
    quat = v[:, best]
    n = float(np.linalg.norm(quat))
    if not math.isfinite(n) or n < 1e-8:
        raise ValueError('Degenerate landmark geometry')
    quat = quat / n
    if quat[0] < 0.0:
        quat = -quat
    return (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))


def _extract_point(pt: Any) -> tuple[float, float, float]:
    if isinstance(pt, dict):
        return float(pt['x']), float(pt['y']), float(pt['z'])
    return float(pt.x), float(pt.y), float(pt.z)


def pose_quaternion_from_landmarks(
    points: Sequence[Any], width: float, height: float
) -> tuple[float, float, float, float]:
    """Camera-agnostic SO(3) unit quaternion from MediaPipe's 3D face landmarks."""
    w, h = float(width), float(height)
    if not (math.isfinite(w) and math.isfinite(h) and w > 0.0 and h > 0.0):
        raise ValueError('Invalid frame dimensions')
    if len(points) < _MIN_LANDMARK_COUNT:
        raise ValueError('Insufficient landmarks for 3D pose estimation')
    obs = np.empty((len(_RIGID_IDS), 3), dtype=np.float64)
    for idx, lm_id in enumerate(_RIGID_IDS):
        x, y, z = _extract_point(points[lm_id])
        obs[idx, 0] = x * w
        obs[idx, 1] = -y * h
        obs[idx, 2] = -z * w
    if not np.isfinite(obs).all():
        raise ValueError('Non-finite landmark coordinates')
    obs -= obs.mean(axis=0)
    if float(np.sum(obs * obs)) < 1e-6:
        raise ValueError('Degenerate landmark geometry')
    return _horn_quaternion(_CANONICAL_A, obs)


def estimate_pose_with_quaternion(
    points: Sequence[Any], width: float, height: float
) -> tuple[dict[str, float], list[float]]:
    """Raw MediaPipe-coordinate Euler angles and unit quaternion from 3D face landmarks."""
    q = pose_quaternion_from_landmarks(points, width, height)
    euler = rotation_to_euler(quaternion_to_rotation(q))
    return euler, [round(v, 6) for v in q]


def estimate_pose_from_landmarks(points: Sequence[Any], width: float, height: float) -> dict[str, float]:
    """Camera-agnostic raw Euler angles (degrees) from 3D face landmarks."""
    return estimate_pose_with_quaternion(points, width, height)[0]


def relative_challenge_pose(q_base: Sequence[float], q_curr: Sequence[float]) -> dict[str, float]:
    """True 3D relative pose in the user's own head frame (R_rel = R_base^T R_curr), in challenge convention."""
    q_rel = quaternion_multiply(quaternion_conjugate(q_base), q_curr)
    return challenge_pose(rotation_to_euler(quaternion_to_rotation(q_rel)))

