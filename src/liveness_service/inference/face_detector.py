"""BlazeFace short-range detector (MediaPipe)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from liveness_service.core.types import FaceBox
from liveness_service.inference.base import MediaPipeModel


@dataclass
class DetectedFace:
    box: FaceBox
    confidence: float


class FaceDetector(MediaPipeModel):
    def __init__(self, path: Path, version: str, min_confidence: float = 0.5):
        super().__init__(path, version)
        from mediapipe.tasks.python import vision

        self._task = vision.FaceDetector.create_from_options(
            vision.FaceDetectorOptions(
                base_options=self._mp.tasks.BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.IMAGE,
                min_detection_confidence=min_confidence,
            )
        )

    def detect(self, rgb: np.ndarray) -> list[DetectedFace]:
        return [
            DetectedFace(FaceBox(d.bounding_box.origin_x, d.bounding_box.origin_y,
                                 d.bounding_box.width, d.bounding_box.height), float(d.categories[0].score))
            for d in self._infer(rgb).detections
        ]
