from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import onnxruntime as ort

from app.schemas.liveness import FaceBox
from app.services.anti_spoofing.crop import auxiliary_spoof_forensics, pad_crop_bgr_nchw
from app.utils.image_processing import ImageSource, load_rgb_image


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class PassivePADService:
    def __init__(
        self,
        v2_model_path: Optional[Union[str, Path]] = None,
        v1se_model_path: Optional[Union[str, Path]] = None,
        live_threshold: float = 0.75,
        spoof_threshold: float = 0.35,
        model_version: str = "pad_minifas_ensemble_v1.0.0",
        providers: Optional[Sequence[str]] = None,
    ):
        self.live_threshold = float(live_threshold)
        self.spoof_threshold = float(spoof_threshold)
        self.model_version = model_version
        prov = list(providers) if providers else ["CPUExecutionProvider"]

        self.models: List[Tuple[str, float, ort.InferenceSession, str, str, int]] = []
        candidates = [("minifasnet_v2", 2.7, v2_model_path), ("minifasnet_v1se", 4.0, v1se_model_path)]
        for name, scale, path in candidates:
            if path and Path(path).is_file():
                sess = ort.InferenceSession(str(path), providers=prov)
                inp = sess.get_inputs()[0]
                out = sess.get_outputs()[0]
                size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 80
                self.models.append((name, scale, sess, inp.name, out.name, size))

        if not self.models:
            raise FileNotFoundError("No Passive PAD ONNX models found. Run bash scripts/download_models.sh")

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

        for name, scale, sess, in_name, out_name, size in self.models:
            tensor = pad_crop_bgr_nchw(rgb_img, box=face_box, scale=scale, out_size=size)
            logits = sess.run([out_name], {in_name: tensor})[0]
            probs = _softmax(logits)[0]
            prob_sum += probs
            # Upstream Silent-Face-Anti-Spoofing convention: class 1 = Live, classes 0 & 2 = Spoof
            per_model[name] = {
                "scale": scale,
                "live_prob": round(float(probs[1]), 4),
                "spoof_prob": round(float(1.0 - probs[1]), 4),
            }

        avg_probs = prob_sum / len(self.models)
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
        frame_results = [self.evaluate_frame(im, face_box=bx) for im, bx in zip(images, face_boxes)]
        live_scores = [r["live_score"] for r in frame_results]
        mean_live = float(np.mean(live_scores)) if live_scores else 0.0
        min_live = float(np.min(live_scores)) if live_scores else 0.0
        spoof_frames = sum(1 for r in frame_results if r["band"] == "SUSPECTED_SPOOF")

        # A high spoof-frame count rejects the sequence even when its mean score is higher.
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
