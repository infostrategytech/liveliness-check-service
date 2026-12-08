"""Data types shared by the face match pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

import numpy as np

from liveness_service.core.types import FaceBox


class MatchReason(str, Enum):
    MATCH_ABOVE_THRESHOLD = "MATCH_ABOVE_THRESHOLD"
    SCORE_BELOW_THRESHOLD = "SCORE_BELOW_THRESHOLD"
    MATCH_INCONCLUSIVE = "MATCH_INCONCLUSIVE"
    ID_PHOTO_UNAVAILABLE = "ID_PHOTO_UNAVAILABLE"
    IMAGE_UNSUITABLE = "IMAGE_UNSUITABLE"
    COMPARISON_TECH_ERROR = "COMPARISON_TECH_ERROR"


class QualityIssue(str, Enum):
    DECODE_FAILED = "DECODE_FAILED"
    NO_FACE = "NO_FACE"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    FACE_TOO_SMALL = "FACE_TOO_SMALL"
    IMAGE_BLURRY = "IMAGE_BLURRY"
    LOW_LIGHT = "LOW_LIGHT"
    OVEREXPOSED = "OVEREXPOSED"
    POSE_NOT_FRONTAL = "POSE_NOT_FRONTAL"


@dataclass(frozen=True)
class LocatedFace:
    """A face found in an image, with the five ArcFace alignment points in pixels.

    Point order: image-left eye, image-right eye, nose tip, image-left mouth corner, image-right mouth corner.
    """

    box: FaceBox
    five_points: np.ndarray
    score: float = 1.0

    @property
    def area(self) -> float:
        return float(self.box.width * self.box.height)


@dataclass
class ImageQuality:
    ok: bool
    issue: Optional[QualityIssue] = None
    notes: list[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"ok": self.ok}
        if self.issue:
            out["sub_reason"] = self.issue.value
        if self.notes:
            out["note"] = ",".join(self.notes)
        out["metrics"] = self.metrics
        return out


@dataclass
class FaceMatchResult:
    status: str  # COMPLETED | ERROR
    reason_code: MatchReason
    similarity_score: Optional[float]
    threshold_applied: float
    selfie_quality: Optional[ImageQuality]
    id_photo_quality: Optional[ImageQuality]
    model_version: str
    latency_ms: float = 0.0
    detail: Optional[str] = None
