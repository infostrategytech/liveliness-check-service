"""Quality gate run on both images before any embedding is computed."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from liveness_service.core.image import rgb_to_luma
from liveness_service.pipelines.face_match.types import ImageQuality, LocatedFace, QualityIssue


@dataclass(frozen=True)
class QualityPolicy:
    """Thresholds per image role. ID photos are older, smaller and softer, so they get looser limits."""

    min_inter_eye_px: float
    min_sharpness: float
    min_brightness: float = 40.0
    max_brightness: float = 225.0
    max_yaw_ratio: float = 0.35  # nose offset from eye midpoint, as a fraction of inter-eye distance
    max_roll_deg: float = 25.0
    allow_multiple_faces: bool = False  # ID documents can carry a ghost portrait; pick the largest face


SELFIE_POLICY = QualityPolicy(min_inter_eye_px=40.0, min_sharpness=40.0)
ID_PHOTO_POLICY = QualityPolicy(min_inter_eye_px=18.0, min_sharpness=12.0, allow_multiple_faces=True)


def _laplacian_var(gray: np.ndarray) -> float:
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    return float(np.var(lap))


def is_grayscale(rgb: np.ndarray, tol: float = 2.0) -> bool:
    arr = rgb.astype(np.float32)
    return float(np.mean(np.abs(arr[..., 0] - arr[..., 1])) + np.mean(np.abs(arr[..., 1] - arr[..., 2]))) < tol


def pick_face(faces: list[LocatedFace], policy: QualityPolicy) -> tuple[Optional[LocatedFace], Optional[QualityIssue]]:
    if not faces:
        return None, QualityIssue.NO_FACE
    if len(faces) > 1 and not policy.allow_multiple_faces:
        return None, QualityIssue.MULTIPLE_FACES
    return max(faces, key=lambda f: f.area), None


def assess(face: LocatedFace, aligned_rgb: np.ndarray, source_rgb: np.ndarray, policy: QualityPolicy) -> ImageQuality:
    pts = face.five_points
    left_eye, right_eye, nose = pts[0], pts[1], pts[2]
    eye_vec = right_eye - left_eye
    inter_eye = float(np.linalg.norm(eye_vec))
    roll = float(np.degrees(np.arctan2(eye_vec[1], eye_vec[0])))
    yaw_ratio = float(abs(nose[0] - (left_eye[0] + right_eye[0]) / 2) / max(inter_eye, 1e-6))

    gray = rgb_to_luma(aligned_rgb.astype(np.float32))
    centre = gray[20:92, 20:92]
    brightness = float(centre.mean())
    sharpness = _laplacian_var(gray)

    metrics = {
        "inter_eye_px": round(inter_eye, 1),
        "roll_deg": round(roll, 1),
        "yaw_ratio": round(yaw_ratio, 3),
        "brightness": round(brightness, 1),
        "sharpness": round(sharpness, 1),
    }
    notes = ["GRAYSCALE"] if is_grayscale(source_rgb) else []

    checks = [
        (inter_eye < policy.min_inter_eye_px, QualityIssue.FACE_TOO_SMALL),
        (yaw_ratio > policy.max_yaw_ratio or abs(roll) > policy.max_roll_deg, QualityIssue.POSE_NOT_FRONTAL),
        (brightness < policy.min_brightness, QualityIssue.LOW_LIGHT),
        (brightness > policy.max_brightness, QualityIssue.OVEREXPOSED),
        (sharpness < policy.min_sharpness, QualityIssue.IMAGE_BLURRY),
    ]
    issue = next((code for failed, code in checks if failed), None)
    return ImageQuality(ok=issue is None, issue=issue, notes=notes, metrics=metrics)
