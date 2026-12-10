"""OpenBiometrics landmark geometry; existing MediaPipe inference is reused."""
import numpy as np

_LEFT_EYE = [362, 385, 387, 263, 373, 380]
# Right eye (6 points for EAR)
_RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Mouth landmarks for MAR (outer lips, vertical + horizontal)
_MOUTH_TOP = 13
_MOUTH_BOTTOM = 14
_MOUTH_LEFT = 78
_MOUTH_RIGHT = 308
_MOUTH_UPPER_INNER = 82
_MOUTH_LOWER_INNER = 87

def _eye_aspect_ratio(landmarks: np.ndarray, eye_indices: list[int]) -> float:
    """Compute the Eye Aspect Ratio (EAR) for 6 eye landmarks.

    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

    where p1, p4 are the horizontal corners and p2-p3, p5-p6 are the
    vertical pairs.
    """
    pts = landmarks[eye_indices]
    # Vertical distances
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    # Horizontal distance
    h = np.linalg.norm(pts[0] - pts[3])
    if h < 1e-6:
        return 0.0
    return float((v1 + v2) / (2.0 * h))


def _mouth_aspect_ratio(landmarks: np.ndarray) -> float:
    """Compute the Mouth Aspect Ratio (MAR).

    MAR = (||upper-lower|| + ||upper_inner-lower_inner||) / (2 * ||left-right||)
    """
    top = landmarks[_MOUTH_TOP]
    bottom = landmarks[_MOUTH_BOTTOM]
    left = landmarks[_MOUTH_LEFT]
    right = landmarks[_MOUTH_RIGHT]
    upper_inner = landmarks[_MOUTH_UPPER_INNER]
    lower_inner = landmarks[_MOUTH_LOWER_INNER]

    v1 = np.linalg.norm(top - bottom)
    v2 = np.linalg.norm(upper_inner - lower_inner)
    h = np.linalg.norm(left - right)

    if h < 1e-6:
        return 0.0
    return float((v1 + v2) / (2.0 * h))


def measure(assessment):
    data = assessment['landmarks']
    points = np.asarray([[p['x'], p['y'], p['z']] for p in data['points']], dtype=float)
    if len(points) < 468 or not np.isfinite(points).all():
        raise ValueError('Invalid movement landmarks')
    for a, b in [(362,263),(33,133),(33,263),(78,308)]:
        if np.linalg.norm(points[a,:2]-points[b,:2]) < 1e-6:
            raise ValueError('Degenerate movement landmarks')
    left = _eye_aspect_ratio(points, _LEFT_EYE)
    right = _eye_aspect_ratio(points, _RIGHT_EYE)
    smile = float(np.linalg.norm(points[78,:2]-points[308,:2]) / np.linalg.norm(points[33,:2]-points[263,:2]))
    pose = assessment['head_pose']
    return {**pose, 'yaw_camera': pose['yaw'], 'face_count': assessment['face_count'],
            'smile': smile, 'blink': min(left,right), 'ear': min(left,right),
            'left_ear': left, 'right_ear': right,
            'jaw_open': data.get('blendshapes', {}).get('jawOpen', 0.0),
            'mar': _mouth_aspect_ratio(points)}
