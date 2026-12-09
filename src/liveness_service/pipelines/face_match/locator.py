"""Face location with five alignment points.

The pipeline depends on the FaceLocator protocol only, so the MediaPipe implementation can be swapped
for SCRFD/RetinaFace (better on small, low-quality ID photos) without touching the service.
"""
from __future__ import annotations

from threading import Lock
from typing import List, Protocol

import numpy as np

from liveness_service.core.types import FaceBox
from liveness_service.pipelines.face_match.types import LocatedFace

# MediaPipe face mesh indices ordered from the viewer's left to right.
_LEFT_EYE = (33, 133)
_RIGHT_EYE = (362, 263)
_NOSE_TIP = 1
_MOUTH_LEFT = 61
_MOUTH_RIGHT = 291


class FaceLocator(Protocol):
    def locate(self, rgb: np.ndarray) -> List[LocatedFace]: ...


def five_points_from_mesh(points_px: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            points_px[list(_LEFT_EYE)].mean(axis=0),
            points_px[list(_RIGHT_EYE)].mean(axis=0),
            points_px[_NOSE_TIP],
            points_px[_MOUTH_LEFT],
            points_px[_MOUTH_RIGHT],
        ]
    )


class MediaPipeFaceLocator:
    """Uses the MediaPipe Face Landmarker mesh to get the five alignment points."""

    def __init__(self, landmarker):
        self._landmarks = landmarker
        self._lock = Lock()  # MediaPipe task objects are not thread-safe

    def locate(self, rgb: np.ndarray) -> List[LocatedFace]:
        h, w = rgb.shape[:2]
        with self._lock:
            result = self._landmarks.extract(rgb)
        faces: List[LocatedFace] = []
        for mesh in result.face_landmarks:
            pts = np.array([[p.x * w, p.y * h] for p in mesh], dtype=np.float64)
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            faces.append(
                LocatedFace(
                    box=FaceBox(x=float(x0), y=float(y0), width=float(x1 - x0), height=float(y1 - y0)),
                    five_points=five_points_from_mesh(pts),
                )
            )
        return faces

    def close(self) -> None:
        self._landmarks.close()
