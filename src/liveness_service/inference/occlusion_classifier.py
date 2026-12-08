"""In-house multi-label occlusion classifier (glasses, covered lower face, other occlusion)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from liveness_service.inference.base import OnnxModel

DEFAULT_LABELS = ["glasses", "covered_lower_face", "other_occlusion"]


@dataclass
class OcclusionPrediction:
    probabilities: Dict[str, float]
    flags: Dict[str, bool]


class OcclusionClassifier(OnnxModel):
    """Takes a 112x112 NCHW float tensor of the face crop; thresholds come from the model's thresholds file."""

    def __init__(self, path: Path, version: str, thresholds_path: Optional[Path] = None,
                 providers: Optional[Sequence[str]] = None):
        super().__init__(path, version, providers)
        self.labels = list(DEFAULT_LABELS)
        self.threshold = 0.50
        self.per_label_thresholds = {lbl: 0.50 for lbl in self.labels}
        if thresholds_path and Path(thresholds_path).is_file():
            meta = json.loads(Path(thresholds_path).read_text())
            self.labels = meta.get("labels", self.labels)
            if isinstance(meta.get("threshold"), (int, float)):
                self.threshold = float(meta["threshold"])
            raw = meta.get("thresholds", {})
            self.per_label_thresholds = {lbl: float(raw.get(lbl, self.threshold)) for lbl in self.labels}

    def predict(self, tensor: np.ndarray) -> OcclusionPrediction:
        probs_vec = self.run(tensor)[0]
        probs = {lbl: round(float(probs_vec[i]), 4) for i, lbl in enumerate(self.labels)}
        flags = {lbl: bool(probs[lbl] >= self.per_label_thresholds[lbl]) for lbl in self.labels}
        return OcclusionPrediction(probs, flags)
