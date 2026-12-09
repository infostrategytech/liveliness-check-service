"""Passive presentation attack detection: MiniFASNet multi-scale ensemble (Silent-Face, Apache-2.0)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from liveness_service.core.image import ImageSource, load_rgb_image
from liveness_service.core.types import FaceBox
from liveness_service.inference.base import OnnxModel
from liveness_service.inference.pad_preprocessing import auxiliary_spoof_forensics, pad_crop_bgr_nchw


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class MiniFASNet(OnnxModel):
    """One ensemble member. `scale` is how much context around the face box the model was trained on."""

    def __init__(self, path: Path, version: str, name: str, scale: float,
                 providers: Optional[Sequence[str]] = None):
        super().__init__(path, version, providers)
        self.name = name
        self.scale = float(scale)
        self.input_size = self.input_shape[2] if isinstance(self.input_shape[2], int) else 80

    def live_probabilities(self, rgb_img, face_box: Optional[FaceBox]) -> np.ndarray:
        tensor = pad_crop_bgr_nchw(rgb_img, box=face_box, scale=self.scale, out_size=self.input_size)
        return _softmax(self.run(tensor))[0]


class PassivePADModel:
    """Averages member probabilities and maps the live score to GENUINE / INCONCLUSIVE / SUSPECTED_SPOOF."""

    def __init__(self, members: Sequence[MiniFASNet], live_threshold: float = 0.75, spoof_threshold: float = 0.35):
        if not members:
            raise ValueError("PassivePADModel needs at least one member model")
        self.members = list(members)
        self.live_threshold = float(live_threshold)
        self.spoof_threshold = float(spoof_threshold)
        self.model_version = "pad_ensemble:" + "+".join(m.version for m in self.members)

    def close(self) -> None:
        for m in self.members:
            m.close()

    def _band_for_score(self, live_score: float) -> str:
        if live_score >= self.live_threshold:
            return "GENUINE"
        if live_score <= self.spoof_threshold:
            return "SUSPECTED_SPOOF"
        return "INCONCLUSIVE"

    def evaluate_frame(
        self,
        image_source: ImageSource,
        face_box: Optional[FaceBox] = None,
        bgr: bool = False,
    ) -> Dict[str, Any]:
        rgb_img = load_rgb_image(image_source, bgr=bgr)
        prob_sum = np.zeros(3, dtype=np.float64)
        per_model: Dict[str, Dict[str, float]] = {}

        for member in self.members:
            probs = member.live_probabilities(rgb_img, face_box)
            prob_sum += probs
            # MiniFASNet uses class 1 for live and classes 0 and 2 for spoof.
            per_model[member.name] = {
                "scale": member.scale,
                "live_prob": round(float(probs[1]), 4),
                "spoof_prob": round(float(1.0 - probs[1]), 4),
            }

        avg_probs = prob_sum / len(self.members)
        live_score = float(avg_probs[1])
        spoof_score = float(1.0 - live_score)
        band = self._band_for_score(live_score)

        return {
            "band": band,
            "live_score": round(live_score, 4),
            "spoof_score": round(spoof_score, 4),
            "thresholds": {"live_high": self.live_threshold, "spoof_low": self.spoof_threshold},
            "per_model": per_model,
            "forensics": auxiliary_spoof_forensics(rgb_img, box=face_box),
            "model_version": self.model_version,
        }

    def evaluate_sequence(
        self,
        images: Sequence[ImageSource],
        face_boxes: Sequence[Optional[FaceBox]],
    ) -> Dict[str, Any]:
        """Score the neutral and challenge frames as one PAD sequence."""
        frame_results = [self.evaluate_frame(im, face_box=bx) for im, bx in zip(images, face_boxes, strict=True)]
        live_scores = [r["live_score"] for r in frame_results]
        mean_live = float(np.mean(live_scores)) if live_scores else 0.0
        min_live = float(np.min(live_scores)) if live_scores else 0.0
        spoof_frames = sum(1 for r in frame_results if r["band"] == "SUSPECTED_SPOOF")

        # Reject sequences with too many spoof frames, even if their mean is live.
        if mean_live <= self.spoof_threshold or spoof_frames >= max(2, (len(frame_results) + 1) // 2):
            band = "SUSPECTED_SPOOF"
        elif mean_live >= self.live_threshold and spoof_frames == 0:
            band = "GENUINE"
        else:
            band = "INCONCLUSIVE"

        return {
            "band": band,
            "mean_live_score": round(mean_live, 4),
            "min_live_score": round(min_live, 4),
            "spoof_frame_count": spoof_frames,
            "frame_live_scores": live_scores,
            "model_version": self.model_version,
        }
