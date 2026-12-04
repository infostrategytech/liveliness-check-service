
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import onnxruntime as ort

from app.schemas.liveness import FaceBox, QualityConfig, QualityReport
from app.services.quality_assessment.metrics import assess_frame_quality
from app.utils.face_crop import DEFAULT_MARGIN, crop_face_square_padded, resize_and_to_nchw
from app.utils.image_processing import ImageSource, load_rgb_image


DEFAULT_LABELS = ["glasses", "covered_lower_face", "other_occlusion"]


def _resolve_instruction(flags: Dict[str, bool], quality: QualityReport) -> Tuple[str, str, Optional[str]]:
    if flags.get("covered_lower_face"):
        return "RECAPTURE", "FACE_PARTIALLY_COVERED", "Make sure your face is not covered"
    if flags.get("other_occlusion"):
        return "RECAPTURE", "FACE_PARTIALLY_COVERED", "Make sure your face is clearly visible"
    if flags.get("glasses"):
        return "RECAPTURE", "GLASSES_DETECTED", "Take off your glasses"
    if "LOW_LIGHT" in quality.flags:
        return "RECAPTURE", "LOW_LIGHT", "Move to a well-lit area"
    if "OVEREXPOSED" in quality.flags:
        return "RECAPTURE", "OVEREXPOSED", "Move away from direct light"
    if "EXCESSIVE_BACKLIGHT" in quality.flags:
        return "RECAPTURE", "EXCESSIVE_BACKLIGHT", "Turn towards a light source"
    if "IMAGE_BLURRY" in quality.flags:
        return "RECAPTURE", "IMAGE_BLURRY", "Hold still"
    if "FACE_TOO_SMALL" in quality.flags:
        return "RECAPTURE", "FACE_TOO_FAR", "Move closer"
    return "OK", "FRAME_ACCEPTABLE", None


class OcclusionONNXService:

    def __init__(
        self,
        model_path: Union[str, Path],
        thresholds_path: Optional[Union[str, Path]] = None,
        model_version: str = "occlusion_v1.0.0",
        quality_cfg: QualityConfig = QualityConfig(),
        providers: Optional[Sequence[str]] = None,
    ):
        self.model_path = Path(model_path)
        self.model_version = model_version
        self.quality_cfg = quality_cfg
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        self.labels = list(DEFAULT_LABELS)
        self.threshold = 0.50
        self.per_label_thresholds = {lbl: 0.50 for lbl in self.labels}

        if thresholds_path and Path(thresholds_path).exists():
            meta = json.loads(Path(thresholds_path).read_text())
            self.labels = meta.get("labels", self.labels)
            if isinstance(meta.get("threshold"), (int, float)):
                self.threshold = float(meta["threshold"])
            raw_t = meta.get("thresholds", {})
            self.per_label_thresholds = {
                lbl: float(raw_t.get(lbl, self.threshold)) for lbl in self.labels
            }

    def analyze_frame(
        self,
        image_source: ImageSource,
        face_box: Optional[FaceBox] = None,
        margin: float = DEFAULT_MARGIN,
        bgr: bool = False,
    ) -> Dict[str, Any]:
        full_img = load_rgb_image(image_source, bgr=bgr)
        square = crop_face_square_padded(full_img, box=face_box, margin=margin)
        crop_112, tensor = resize_and_to_nchw(square)
        quality = assess_frame_quality(full_img, crop_112, box=face_box, cfg=self.quality_cfg)

        probs_vec = self.session.run([self.output_name], {self.input_name: tensor})[0][0]
        probs = {lbl: round(float(probs_vec[i]), 4) for i, lbl in enumerate(self.labels)}
        flags = {lbl: bool(probs[lbl] >= self.per_label_thresholds[lbl]) for lbl in self.labels}

        status, reason_code, instruction = _resolve_instruction(flags, quality)
        return {
            "status": status,
            "reason_code": reason_code,
            "instruction": instruction,
            "threshold": self.threshold,
            "probabilities": probs,
            "occlusion_flags": flags,
            "quality": asdict(quality),
            "model_version": self.model_version,
        }
