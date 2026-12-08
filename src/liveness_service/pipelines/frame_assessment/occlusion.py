"""Occlusion and image quality gate for a single frame: decides RECAPTURE vs OK and the user instruction."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Optional, Tuple

from liveness_service.core.face_crop import DEFAULT_MARGIN, crop_face_square_padded, resize_and_to_nchw
from liveness_service.core.image import ImageSource, load_rgb_image
from liveness_service.core.types import FaceBox, QualityConfig, QualityReport
from liveness_service.inference.occlusion_classifier import OcclusionClassifier
from liveness_service.pipelines.quality.metrics import assess_frame_quality


def resolve_instruction(flags: Dict[str, bool], quality: QualityReport) -> Tuple[str, str, Optional[str]]:
    if flags.get("covered_lower_face"):
        return "RECAPTURE", "FACE_PARTIALLY_COVERED", "Make sure your face is not covered"
    if flags.get("other_occlusion"):
        return "RECAPTURE", "FACE_PARTIALLY_COVERED", "Make sure your face is clearly visible"
    if flags.get("glasses"):
        return "RECAPTURE", "GLASSES_DETECTED", "Take off your glasses"
    for flag, code, text in (
        ("LOW_LIGHT", "LOW_LIGHT", "Move to a well-lit area"),
        ("OVEREXPOSED", "OVEREXPOSED", "Move away from direct light"),
        ("EXCESSIVE_BACKLIGHT", "EXCESSIVE_BACKLIGHT", "Turn towards a light source"),
        ("IMAGE_BLURRY", "IMAGE_BLURRY", "Hold still"),
        ("FACE_TOO_SMALL", "FACE_TOO_FAR", "Move closer"),
    ):
        if flag in quality.flags:
            return "RECAPTURE", code, text
    return "OK", "FRAME_ACCEPTABLE", None


class OcclusionQualityGate:
    def __init__(self, classifier: OcclusionClassifier, quality_cfg: QualityConfig = QualityConfig()):
        self.classifier = classifier
        self.quality_cfg = quality_cfg

    @property
    def model_version(self) -> str:
        return self.classifier.version

    @property
    def threshold(self) -> float:
        return self.classifier.threshold

    def analyze_frame(self, image_source: ImageSource, face_box: Optional[FaceBox] = None,
                      margin: float = DEFAULT_MARGIN, bgr: bool = False) -> Dict[str, Any]:
        full_img = load_rgb_image(image_source, bgr=bgr)
        square = crop_face_square_padded(full_img, box=face_box, margin=margin)
        crop_112, tensor = resize_and_to_nchw(square)
        quality = assess_frame_quality(full_img, crop_112, box=face_box, cfg=self.quality_cfg)
        pred = self.classifier.predict(tensor)
        status, reason_code, instruction = resolve_instruction(pred.flags, quality)
        return {
            "status": status,
            "reason_code": reason_code,
            "instruction": instruction,
            "threshold": self.threshold,
            "probabilities": pred.probabilities,
            "occlusion_flags": pred.flags,
            "quality": asdict(quality),
            "model_version": self.model_version,
        }
