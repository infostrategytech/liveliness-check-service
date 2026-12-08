"""One place that turns a decision into metrics and a prediction-log record."""
from __future__ import annotations

from typing import Any, Dict

from liveness_service.monitoring import metrics as m
from liveness_service.monitoring.prediction_log import PredictionLogger
from liveness_service.pipelines.face_match.types import FaceMatchResult


class DecisionRecorder:
    def __init__(self, prediction_logger: PredictionLogger):
        self._log = prediction_logger

    def face_match(self, result: FaceMatchResult, meta: Dict[str, Any]) -> None:
        mv = result.model_version
        m.FACE_MATCH_REQUESTS.labels(result.reason_code.value, mv).inc()
        m.FACE_MATCH_LATENCY.labels(mv).observe(result.latency_ms / 1000)
        if result.similarity_score is not None:
            m.FACE_MATCH_SCORE.labels(mv).observe(result.similarity_score)
        for name, q in (("selfie", result.selfie_quality), ("id_photo", result.id_photo_quality)):
            if q is not None and q.issue is not None:
                m.FACE_MATCH_QUALITY_FAILURES.labels(name, q.issue.value).inc()
        self._log.log({
            "task": "face_match", **meta,
            "reason_code": result.reason_code.value,
            "score": result.similarity_score,
            "threshold": result.threshold_applied,
            "model_version": mv,
            "latency_ms": result.latency_ms,
            "selfie_quality": result.selfie_quality.to_dict() if result.selfie_quality else None,
            "id_quality": result.id_photo_quality.to_dict() if result.id_photo_quality else None,
        })

    def liveness(self, endpoint: str, result: Dict[str, Any], meta: Dict[str, Any]) -> None:
        status, reason = str(result.get("status")), str(result.get("reason_code"))
        m.LIVENESS_DECISIONS.labels(endpoint, status, reason).inc()
        pad = result.get("passive_pad") or {}
        if "live_score" in pad:
            m.PAD_LIVE_SCORE.labels(pad.get("model_version", "unknown")).observe(pad["live_score"])
        # Quality metrics (numbers only, no image) so thresholds can be recalibrated from real traffic.
        q = (result.get("occlusion") or {}).get("quality") or {}
        quality = {k: q.get(k) for k in ("face_min_side_px", "sharpness", "face_brightness", "bg_brightness",
                                         "backlight_diff", "flags")} if q else None
        self._log.log({"task": "liveness", "endpoint": endpoint, **meta, "status": status, "reason_code": reason,
                       "pad_live_score": pad.get("live_score"), "pad_band": pad.get("band"),
                       "model_version": result.get("model_version"), "quality": quality})
