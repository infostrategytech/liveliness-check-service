
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class FaceBox:

    x: float
    y: float
    width: float
    height: float


@dataclass
class QualityConfig:

    min_face_px: int = 64
    min_sharpness: float = 20.0
    min_face_brightness: float = 30.0
    max_face_brightness: float = 242.0
    max_backlight_diff: float = 85.0
    backlight_face_ceiling: float = 105.0


@dataclass
class QualityReport:

    suitable: bool
    flags: List[str] = field(default_factory=list)
    face_min_side_px: float = 0.0
    sharpness: float = 0.0
    face_brightness: float = 0.0
    bg_brightness: float = 0.0
    backlight_diff: float = 0.0


@dataclass
class ChallengeSession:

    session_id: str
    nonce: str
    challenges: List[str]
    created_at: float
    expires_at: float
    max_attempts: int = 3
    attempts: int = 0
    nonce_consumed: bool = False
    status: str = "IN_PROGRESS"
    verified_selfie_sha256: Optional[str] = None
    last_reason_code: Optional[str] = None
    kyc_session_id: Optional[str] = None  # set when the passive stage opens the session
    capture_sha256: Optional[str] = None  # neutral frame the session was issued for
    steps: Dict[int, Any] = field(default_factory=dict)  # challenge steps already measured (streamed uploads)
    step_failures: int = 0


def parse_face_box(raw: Optional[Dict[str, Any]]) -> Optional[FaceBox]:
    if not isinstance(raw, dict):
        return None
    try:
        x = float(raw.get("x", raw.get("originX", 0.0)))
        y = float(raw.get("y", raw.get("originY", 0.0)))
        w = float(raw.get("width", 0.0))
        h = float(raw.get("height", 0.0))
        return FaceBox(x=x, y=y, width=w, height=h) if (w > 0 and h > 0) else None
    except (TypeError, ValueError):
        return None
