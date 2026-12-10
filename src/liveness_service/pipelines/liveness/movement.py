"""Movement measurements for active challenges, taken from a server-side FrameAssessor result.

The client never supplies these numbers in server-derived mode: every sample comes from pixels the server decoded.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Sequence

from liveness_service.pipelines.liveness.catalog import HEAD_TURN_CHALLENGES

LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
REQUIRED_BLENDSHAPES = ("mouthSmileLeft", "mouthSmileRight", "eyeBlinkLeft", "eyeBlinkRight", "jawOpen")


class MovementUnavailable(ValueError):
    """The assessment lacks a measurement required for this challenge."""


def measure_movement(assessment: Dict[str, Any], *, require_expressions: bool = True) -> Dict[str, float]:
    """One sample for the capture-trace state machine.

    For unmirrored input, MediaPipe's positive camera yaw points toward the user's left.
    The catalogue uses negative yaw for the user's left.
    ear, mar and yaw_proxy are geometric diagnostics only; acceptance uses the catalogue metrics.
    """
    pose = assessment.get("head_pose")
    landmarks = assessment.get("landmarks") or {}
    shapes = landmarks.get("blendshapes") or {}
    if not pose:
        raise MovementUnavailable("Head pose missing from the frame assessment")
    has_expressions = all(k in shapes for k in REQUIRED_BLENDSHAPES)
    if require_expressions and not has_expressions:
        raise MovementUnavailable("Blendshapes missing from the frame assessment")

    sample: Dict[str, float] = {
        "yaw": -float(pose["yaw"]),
        "yaw_camera": float(pose["yaw"]),
        "pitch": float(pose["pitch"]),
        "roll": float(pose.get("roll", 0.0)),
        "face_count": int(assessment.get("face_count") or 0),
    }
    if has_expressions:
        sample.update(
            smile=(shapes["mouthSmileLeft"] + shapes["mouthSmileRight"]) / 2,
            blink=min(shapes["eyeBlinkLeft"], shapes["eyeBlinkRight"]),
            jaw_open=shapes["jawOpen"],
        )
    points = landmarks.get("points") or []
    if len(points) >= 468:
        sample.update(_geometry(points, assessment["image"]["width"], assessment["image"]["height"]))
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
