
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from liveness_service.core.types import FaceBox
from liveness_service.pipelines.frame_assessment.occlusion import OcclusionQualityGate
from liveness_service.pipelines.liveness.catalog import RELAXED_OTHER_OCCLUSION_CHALLENGES


def check_session_occlusions(
    occlusion_service: Optional[OcclusionQualityGate],
    neutral_img: Image.Image,
    neutral_box: Optional[FaceBox],
    step_imgs: Sequence[Image.Image],
    step_boxes: Sequence[Optional[FaceBox]],
    expected_challenges: Sequence[str],
) -> Tuple[Optional[Tuple[str, str, Dict[str, Any]]], Optional[Dict[str, Any]], List[Dict[str, float]]]:
    if occlusion_service is None:
        return None, None, []

    neutral_report = occlusion_service.analyze_frame(neutral_img, face_box=neutral_box)
    if neutral_report["status"] != "OK":
        return (
            (
                neutral_report["reason_code"],
                neutral_report["instruction"] or "Please adjust your position and try again.",
                {"frame": "neutral", "occlusion_report": neutral_report},
            ),
            neutral_report,
            [],
        )

    step_probs: List[Dict[str, float]] = []
    for idx, (s_img, s_box, code) in enumerate(zip(step_imgs, step_boxes, expected_challenges, strict=True)):
        rep = occlusion_service.analyze_frame(s_img, face_box=s_box)
        probs = rep["probabilities"]
        flags = rep["occlusion_flags"]
        step_probs.append(probs)

        other_hit = (
            probs.get("other_occlusion", 0.0) >= 0.82
            if code in RELAXED_OTHER_OCCLUSION_CHALLENGES
            else bool(flags.get("other_occlusion"))
        )
        if flags.get("covered_lower_face"):
            return (
                ("FACE_PARTIALLY_COVERED", "Make sure your face is not covered", {"frame": f"step_{idx}", "challenge": code, "probabilities": probs}),
                neutral_report,
                step_probs,
            )
        if other_hit:
            return (
                ("FACE_PARTIALLY_COVERED", "Make sure your face is clearly visible", {"frame": f"step_{idx}", "challenge": code, "probabilities": probs}),
                neutral_report,
                step_probs,
            )
        if flags.get("glasses"):
            return (
                ("GLASSES_DETECTED", "Take off your glasses", {"frame": f"step_{idx}", "challenge": code, "probabilities": probs}),
                neutral_report,
                step_probs,
            )

    return None, neutral_report, step_probs
