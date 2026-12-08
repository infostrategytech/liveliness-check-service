"""Prometheus metrics for live dashboards and alerts."""
from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

_SCORE_BUCKETS = tuple(round(x * 0.05, 2) for x in range(-4, 21))

FACE_MATCH_REQUESTS = Counter("face_match_requests_total", "Face match results by reason code",
                              ["reason_code", "model_version"])
FACE_MATCH_LATENCY = Histogram("face_match_latency_seconds", "End-to-end face match latency", ["model_version"],
                               buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.5, 5.0))
FACE_MATCH_SCORE = Histogram("face_match_similarity", "Similarity score distribution (drift signal)",
                             ["model_version"], buckets=_SCORE_BUCKETS)
FACE_MATCH_QUALITY_FAILURES = Counter("face_match_quality_failures_total", "Quality gate failures",
                                      ["image", "sub_reason"])
LIVENESS_DECISIONS = Counter("liveness_decisions_total", "Liveness outcomes by status and reason",
                             ["endpoint", "status", "reason_code"])
PAD_LIVE_SCORE = Histogram("pad_live_score", "Passive PAD live score distribution (drift signal)",
                           ["model_version"], buckets=tuple(round(x * 0.05, 2) for x in range(0, 21)))


def metrics_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
