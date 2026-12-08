"""Test doubles for the face match pipeline (no model files needed)."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from liveness_service.core.types import FaceBox
from liveness_service.pipelines.face_match.alignment import ARCFACE_TEMPLATE
from liveness_service.pipelines.face_match.quality import QualityPolicy
from liveness_service.pipelines.face_match.types import LocatedFace

LENIENT = QualityPolicy(min_inter_eye_px=1, min_sharpness=0, min_brightness=0, max_brightness=255,
                        allow_multiple_faces=False)


def jpeg(seed: int = 0, size: int = 320, value: int | None = None) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(60, 200, (size, size, 3), dtype=np.uint8) if value is None else \
        np.full((size, size, 3), value, np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def face_at(scale: float = 2.0, offset=(50.0, 40.0)) -> LocatedFace:
    pts = ARCFACE_TEMPLATE * scale + np.array(offset)
    x0, y0 = pts.min(0) - 20
    x1, y1 = pts.max(0) + 20
    return LocatedFace(box=FaceBox(x0, y0, x1 - x0, y1 - y0), five_points=pts)


class FakeLocator:
    def __init__(self, faces_per_call=None):
        self.faces_per_call = list(faces_per_call or [])

    def locate(self, rgb):
        return self.faces_per_call.pop(0) if self.faces_per_call else [face_at()]


class FakeEmbedder:
    """Returns queued unit vectors so a test controls the similarity score exactly."""

    model_version = "fake_embedder_v0"

    def __init__(self, vectors=None, error: Exception | None = None):
        self.vectors = list(vectors or [])
        self.error = error

    def embed(self, aligned):
        assert aligned.shape == (112, 112, 3)
        if self.error:
            raise self.error
        return self.vectors.pop(0)


def pair_with_score(score: float) -> list[np.ndarray]:
    a = np.array([1.0, 0.0])
    b = np.array([score, np.sqrt(max(0.0, 1 - score**2))])
    return [a, b]
