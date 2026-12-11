"""1:1 face verification: live capture against the BVN/NIN photo."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import UnidentifiedImageError

from liveness_service.core.image import decode_camera_frame
from liveness_service.inference.face_embedder import FaceEmbedder
from liveness_service.pipelines.face_match.alignment import align_face
from liveness_service.pipelines.face_match.decision import cosine_similarity, decide
from liveness_service.pipelines.face_match.locator import FaceLocator
from liveness_service.pipelines.face_match.quality import (
    ID_PHOTO_POLICY,
    SELFIE_POLICY,
    QualityPolicy,
    assess,
    pick_face,
)
from liveness_service.pipelines.face_match.types import FaceMatchResult, ImageQuality, MatchReason, QualityIssue

logger = logging.getLogger(__name__)

# Upscale small ID photos before landmark detection, then map points back.
_MIN_LOCATE_SIDE = 256


@dataclass
class PreparedFace:
    aligned: np.ndarray
    quality: ImageQuality


class FaceMatchPipeline:
    """Live capture vs BVN/NIN photo. Stages: locate, align, quality-gate, embed, score, decide."""

    def __init__(
        self,
        locator: FaceLocator,
        embedder: FaceEmbedder,
        inconclusive_margin: float = 0.05,
        selfie_policy: QualityPolicy = SELFIE_POLICY,
        id_policy: QualityPolicy = ID_PHOTO_POLICY,
        max_pixels: int = 4_000_000,
    ):
        self._locator = locator
        self._embedder = embedder
        self._margin = inconclusive_margin
        self._selfie_policy = selfie_policy
        self._id_policy = id_policy
        self._max_pixels = max_pixels

    @property
    def model_version(self) -> str:
        return self._embedder.model_version

    @property
    def inconclusive_margin(self) -> float:
        return self._margin

    # Image preparation
    def _decode(self, data: bytes) -> np.ndarray:
        return np.asarray(decode_camera_frame(data, max_pixels=self._max_pixels), dtype=np.uint8)

    def _locate(self, rgb: np.ndarray):
        h, w = rgb.shape[:2]
        scale = max(1.0, _MIN_LOCATE_SIDE / min(h, w))
        if scale == 1.0:
            return self._locator.locate(rgb)
        big = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_CUBIC)
        faces = self._locator.locate(big)
        return [type(f)(box=f.box, five_points=f.five_points / scale, score=f.score) for f in faces]

    def prepare(self, data: bytes, policy: QualityPolicy) -> Tuple[Optional[PreparedFace], ImageQuality]:
        try:
            rgb = self._decode(data)
        except (ValueError, OSError, UnidentifiedImageError) as exc:
            logger.info("face_match.decode_failed", extra={"error": str(exc)})
            return None, ImageQuality(ok=False, issue=QualityIssue.DECODE_FAILED)
        face, issue = pick_face(self._locate(rgb), policy)
        if face is None:
            return None, ImageQuality(ok=False, issue=issue)
        aligned = align_face(rgb, face.five_points)
        quality = assess(face, aligned, rgb, policy)
        return PreparedFace(aligned=aligned, quality=quality), quality

    def embed_image(self, data: bytes, role: str = "selfie") -> Tuple[Optional[np.ndarray], ImageQuality]:
        """Quality-gated embedding for one image. Used by compare() and by offline evaluation."""
        policy = self._selfie_policy if role == "selfie" else self._id_policy
        prepared, quality = self.prepare(data, policy)
        if prepared is None or not quality.ok:
            return None, quality
        return self._embedder.embed(prepared.aligned), quality

    def _embed_pair(self, a: np.ndarray, b: np.ndarray):
        many = getattr(self._embedder, "embed_many", None)
        return tuple(many([a, b])) if many else (self._embedder.embed(a), self._embedder.embed(b))

    # Comparison
    def compare(self, selfie: bytes, id_photo: Optional[bytes], threshold: float) -> FaceMatchResult:
        start = time.perf_counter()

        def result(status, reason, score=None, sq=None, iq=None, detail=None) -> FaceMatchResult:
            return FaceMatchResult(
                status=status,
                reason_code=reason,
                similarity_score=score,
                threshold_applied=threshold,
                selfie_quality=sq,
                id_photo_quality=iq,
                model_version=self.model_version,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                detail=detail,
            )

        if not id_photo:
            return result("COMPLETED", MatchReason.ID_PHOTO_UNAVAILABLE)
        try:
            # Quality-check both images before embedding.
            selfie_face, sq = self.prepare(selfie, self._selfie_policy)
            id_face, iq = self.prepare(id_photo, self._id_policy)
            if not (sq.ok and iq.ok):
                failed = "selfie" if not sq.ok else "id_photo"
                return result("COMPLETED", MatchReason.IMAGE_UNSUITABLE, sq=sq, iq=iq, detail=failed)
            selfie_emb, id_emb = self._embed_pair(selfie_face.aligned, id_face.aligned)
            score = cosine_similarity(selfie_emb, id_emb)
        except Exception:
            logger.exception("face_match.tech_error")
            return result("ERROR", MatchReason.COMPARISON_TECH_ERROR)
        return result("COMPLETED", decide(score, threshold, self._margin), score=score, sq=sq, iq=iq)
