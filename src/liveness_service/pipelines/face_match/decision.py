"""Score and decision rules. Kept pure so evaluation and the API use the same logic."""
from __future__ import annotations

from decimal import Decimal

import numpy as np

from liveness_service.pipelines.face_match.types import MatchReason


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Embeddings are L2-normalised, so the dot product is the cosine similarity in [-1, 1]."""
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def inconclusive_lower_bound(threshold: float, inconclusive_margin: float) -> float:
    """Compute the configured decimal boundary without binary subtraction drift."""
    return float(Decimal(str(threshold)) - Decimal(str(inconclusive_margin)))


def decide(score: float, threshold: float, inconclusive_margin: float) -> MatchReason:
    """Map a score to a reason code. Scores just under the threshold are inconclusive, never a hard no."""
    if score >= threshold:
        return MatchReason.MATCH_ABOVE_THRESHOLD
    if score >= inconclusive_lower_bound(threshold, inconclusive_margin):
        return MatchReason.MATCH_INCONCLUSIVE
    return MatchReason.SCORE_BELOW_THRESHOLD
