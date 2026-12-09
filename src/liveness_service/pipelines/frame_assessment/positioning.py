"""Face positioning checks for a camera frame.

The face ratio is measured against the shorter image side, so the same thresholds hold for portrait phones,
landscape webcams and tablets alike.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class PositioningConfig:
    min_ratio: float = 0.25
    max_ratio: float = 0.75
    center_tolerance: float = 0.15
    min_face_px: float = 150.0
    edge_margin: float = 0.02


DEFAULT_POSITIONING = PositioningConfig()


def assess_position(box, width, height, config: PositioningConfig = DEFAULT_POSITIONING) -> str:
    x, y, w, h = box.x, box.y, box.width, box.height
    if not all(math.isfinite(v) for v in (x, y, w, h, width, height)) or min(w, h, width, height) <= 0:
        return 'INVALID_FACE_BOX'
    mx, my = width * config.edge_margin, height * config.edge_margin
    if x < mx or y < my or x + w > width - mx or y + h > height - my:
        return 'FACE_OUT_OF_FRAME'
    ratio = w / min(width, height)
    if min(w, h) < config.min_face_px or ratio < config.min_ratio:
        return 'FACE_TOO_FAR'
    if ratio > config.max_ratio:
        return 'FACE_TOO_CLOSE'
    if (abs((x + w / 2) / width - .5) > config.center_tolerance
            or abs((y + h / 2) / height - .5) > config.center_tolerance):
        return 'FACE_NOT_CENTERED'
    return 'OK'


def positioning_metrics(box, width, height, config: PositioningConfig = DEFAULT_POSITIONING) -> dict:
    """Measured values next to the thresholds, so a client or a log line shows why a frame was rejected."""
    short = min(width, height)
    return {
        'face_ratio': round(box.width / short, 4) if short > 0 else None,
        'center_x': round((box.x + box.width / 2) / width, 4) if width > 0 else None,
        'center_y': round((box.y + box.height / 2) / height, 4) if height > 0 else None,
        'face_min_side_px': round(min(box.width, box.height), 1),
        'thresholds': asdict(config),
    }
