"""Six-point pose estimation adapted from OpenBiometrics (MIT)."""
import cv2
import numpy as np

_POSE_LANDMARK_IDS = [
    1,    # Nose tip
    152,  # Chin
    33,   # Left eye left corner
    263,  # Right eye right corner
    78,   # Mouth left corner
    308,  # Mouth right corner
]

# Canonical 3D face model points (approximate, in arbitrary units).
# Coordinates follow OpenCV convention: X right, Y down, Z forward.
_3D_FACE_MODEL = np.array(
    [
        [0.0, 0.0, 0.0],         # Nose tip
        [0.0, 63.6, -12.5],      # Chin
        [-43.3, -32.7, -26.0],   # Left eye left corner
        [43.3, -32.7, -26.0],    # Right eye right corner
        [-28.9, 28.9, -24.1],    # Mouth left corner
        [28.9, 28.9, -24.1],     # Mouth right corner
    ],
    dtype=np.float64,
)


def _estimate_head_pose(
    landmarks: np.ndarray,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float]:
    """Estimate head yaw, pitch, roll using cv2.solvePnP.

    Args:
        landmarks: (468, 3) normalised landmarks from MediaPipe.
        image_width: Width of the source image in pixels.
        image_height: Height of the source image in pixels.

    Returns:
        (yaw, pitch, roll) in degrees.
    """
    # Convert normalised landmark positions to pixel coordinates
    image_points = np.array(
        [
            [
                landmarks[idx][0] * image_width,
                landmarks[idx][1] * image_height,
            ]
            for idx in _POSE_LANDMARK_IDS
        ],
        dtype=np.float64,
    )

    # Approximate camera matrix (focal length ~ image width)
    focal_length = float(image_width)
    center = (image_width / 2.0, image_height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vec, translation = cv2.solvePnP(
        _3D_FACE_MODEL,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if not success or not np.isfinite(rotation_vec).all() or translation[2, 0] <= 0:
        raise ValueError("Head pose solvePnP failed")

    rotation_mat, _ = cv2.Rodrigues(rotation_vec)

    # Decompose rotation matrix into Euler angles
    sy = np.sqrt(rotation_mat[0, 0] ** 2 + rotation_mat[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = np.degrees(np.arctan2(rotation_mat[2, 1], rotation_mat[2, 2]))
        yaw = np.degrees(np.arctan2(-rotation_mat[2, 0], sy))
        roll = np.degrees(np.arctan2(rotation_mat[1, 0], rotation_mat[0, 0]))
    else:
        pitch = np.degrees(np.arctan2(-rotation_mat[1, 2], rotation_mat[1, 1]))
        yaw = np.degrees(np.arctan2(-rotation_mat[2, 0], sy))
        roll = 0.0

    return float(yaw), float(pitch), float(roll)


def estimate_pose(points, width, height):
    landmarks = np.asarray([[p['x'], p['y'], p['z']] for p in points], dtype=np.float64)
    if landmarks.shape[0] < 468 or not np.isfinite(landmarks).all() or min(width, height) <= 0:
        raise ValueError('Invalid pose landmarks')
    try:
        angles = _estimate_head_pose(landmarks, width, height)
    except cv2.error as exc:
        raise ValueError('Head pose unavailable') from exc
    return dict(zip(('yaw', 'pitch', 'roll'), angles))
