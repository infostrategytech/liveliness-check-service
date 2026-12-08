"""MediaPipe Face Landmarker: 478-point mesh, blendshapes and head transformation matrix."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from liveness_service.inference.base import MediaPipeModel


class FaceLandmarker(MediaPipeModel):
    def __init__(self, path: Path, version: str, detection_confidence: float = 0.5,
                 presence_confidence: float = 0.5, num_faces: int = 2):
        super().__init__(path, version)
        from mediapipe.tasks.python import vision

        self._task = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=self._mp.tasks.BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=num_faces,
                min_face_detection_confidence=detection_confidence,
                min_face_presence_confidence=presence_confidence,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )

    def extract(self, rgb: np.ndarray):
        return self._infer(rgb)
