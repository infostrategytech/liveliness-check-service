import numpy as np


def estimate_pose(matrix):
    """Euler angles in MediaPipe camera coordinates, R = Rz(roll) Ry(yaw) Rx(pitch)."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError('Invalid facial transformation matrix')
    u, s, vt = np.linalg.svd(matrix[:3, :3])
    if min(s) < 1e-8:
        raise ValueError('Degenerate facial transformation matrix')
    r = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    yaw = np.arctan2(-r[2, 0], np.hypot(r[0, 0], r[1, 0]))
    if np.hypot(r[0, 0], r[1, 0]) > 1e-6:
        pitch = np.arctan2(r[2, 1], r[2, 2])
        roll = np.arctan2(r[1, 0], r[0, 0])
    else:
        pitch = np.arctan2(-r[1, 2], r[1, 1])
        roll = 0.0
    return dict(zip(('yaw', 'pitch', 'roll'), (round(float(v), 2) for v in np.degrees([yaw, pitch, roll])), strict=True))
