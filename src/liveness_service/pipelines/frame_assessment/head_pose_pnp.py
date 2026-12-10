"""OpenBiometrics-compatible six-point PnP geometry and Euler convention."""
import cv2
import numpy as np


LANDMARK_IDS = (1, 152, 33, 263, 78, 308)
# Generic face in OpenCV coordinates: x right, y down, z away from camera.
MODEL_POINTS = np.array([(0,0,0),(0,63.6,-12.5),(-43.3,-32.7,-26),
                         (43.3,-32.7,-26),(-28.9,28.9,-24.1),(28.9,28.9,-24.1)], dtype=np.float64)

def estimate_pose_pnp(points, width, height):
    if min(width, height) <= 0 or len(points) <= max(LANDMARK_IDS):
        raise ValueError("Missing landmarks or invalid image size")
    pixels = np.array([(points[i]["x"]*width, points[i]["y"]*height)
                       for i in LANDMARK_IDS], dtype=np.float64)
    if not np.isfinite(pixels).all():
        raise ValueError("Non-finite landmarks")
    focal = float(width)
    camera = np.array([[focal,0,width/2],[0,focal,height/2],[0,0,1]], dtype=np.float64)
    distortion = np.zeros((4,1))
    ok, rotation, translation = cv2.solvePnP(MODEL_POINTS, pixels, camera, distortion,
                                             flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError("PnP failed")
    r, _ = cv2.Rodrigues(rotation)
    if np.any((MODEL_POINTS @ r.T + translation.ravel())[:,2] <= 0):
        raise ValueError("PnP points behind camera")
    projected, _ = cv2.projectPoints(MODEL_POINTS, rotation, translation, camera, distortion)
    error = float(np.sqrt(np.mean(np.sum((projected.reshape(-1,2)-pixels)**2, axis=1))))
    sy = np.hypot(r[0,0], r[1,0])
    yaw = np.degrees(np.arctan2(-r[2,0], sy))
    pitch = np.degrees(np.arctan2(r[2,1], r[2,2]) if sy >= 1e-6 else np.arctan2(-r[1,2], r[1,1]))
    roll = np.degrees(np.arctan2(r[1,0], r[0,0])) if sy >= 1e-6 else 0.0
    return dict(yaw=float(yaw), pitch=float(pitch), roll=float(roll), reprojection_error_px=round(error,2))
