"""Movement measurements for active challenges, taken from a server-side FrameAssessor result.

The client never supplies these numbers in server-derived mode: every sample comes from pixels the server decoded.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Sequence

from liveness_service.pipelines.frame_assessment.head_pose import challenge_pose, estimate_pose_with_quaternion
from liveness_service.pipelines.liveness.catalog import HEAD_TURN_CHALLENGES

LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
REQUIRED_BLENDSHAPES = ("mouthSmileLeft", "mouthSmileRight", "eyeBlinkLeft", "eyeBlinkRight", "jawOpen")


class MovementUnavailable(ValueError):
    """The assessment lacks a measurement required for this challenge."""


def measure_movement(assessment: Dict[str, Any], require_expressions: bool = True) -> Dict[str, Any]:
    """One sample for the capture-trace state machine.

    Pose follows challenge_pose: a turn to the user's own left reads negative, looking up reads positive.
    When 3D landmarks are present, pose and unit quaternion pose_q come from camera-agnostic rigid Procrustes.
    ear, mar and yaw_proxy are geometric diagnostics only; acceptance uses the catalogue metrics.
    """
    pose = assessment.get("head_pose")
    landmarks = assessment.get("landmarks") or {}
    shapes = landmarks.get("blendshapes") or {}
    points = landmarks.get("points") or []
    if require_expressions and any(k not in shapes for k in REQUIRED_BLENDSHAPES):
        raise MovementUnavailable("Head pose or blendshapes missing from the frame assessment")

    pose_q = assessment.get("pose_q")
    img = assessment.get("image") or {}
    if len(points) >= 468 and img.get("width") and img.get("height"):
        try:
            pose, pose_q = estimate_pose_with_quaternion(points, img["width"], img["height"])
        except ValueError:
            pass
    if not pose:
        raise MovementUnavailable("Head pose or blendshapes missing from the frame assessment")

    p = challenge_pose(pose)
    sample: Dict[str, Any] = {
        "yaw": p["yaw"],
        "yaw_camera": float(pose["yaw"]),
        "pitch": p["pitch"],
        "roll": p["roll"],
        "face_count": int(assessment.get("face_count") or 0),
    }
    if pose_q is not None:
        sample["pose_q"] = pose_q
    if all(key in shapes for key in REQUIRED_BLENDSHAPES):
        sample.update(
            smile=(float(shapes["mouthSmileLeft"]) + float(shapes["mouthSmileRight"])) / 2,
            blink=(float(shapes["eyeBlinkLeft"]) + float(shapes["eyeBlinkRight"])) / 2,
            jaw_open=float(shapes["jawOpen"]),
        )
    if len(points) >= 468:
        sample.update(_geometry(points, img["width"], img["height"]))
    return sample


def _geometry(points: Sequence[Dict[str, float]], w: float, h: float) -> Dict[str, float]:
    def dist(i: int, j: int) -> float:
        return math.hypot((points[i]["x"] - points[j]["x"]) * w, (points[i]["y"] - points[j]["y"]) * h)

    def ear(ids) -> float:
        a, b, c, d, e, f = ids
        return (dist(b, f) + dist(c, e)) / (2 * max(dist(a, d), 1e-6))

    out = {"ear": (ear(LEFT_EYE) + ear(RIGHT_EYE)) / 2,
           "mar": dist(13, 14) / max(dist(78, 308), 1e-6)}
    ax, ay = points[33]["x"] * w, points[33]["y"] * h
    bx, by = points[263]["x"] * w, points[263]["y"] * h
    nx, ny = points[1]["x"] * w, points[1]["y"] * h
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom > 1e-6:
        out["yaw_proxy"] = 1 - 2 * ((nx - ax) * dx + (ny - ay) * dy) / denom
    return out


def measure_challenge_movement(assessment, code):
    """Use the frame assessor's single MediaPipe pose for guidance and evidence."""
    return measure_movement(assessment, require_expressions=code not in HEAD_TURN_CHALLENGES)
