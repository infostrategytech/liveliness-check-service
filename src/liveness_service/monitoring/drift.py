"""Compares a recent window of production decisions with a reference window from the prediction log."""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

PSI_WARN, PSI_ALERT = 0.1, 0.25


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index over quantile bins of the reference distribution."""
    if len(reference) < bins or len(current) == 0:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.clip(np.histogram(reference, edges)[0] / len(reference), 1e-6, None)
    cur = np.clip(np.histogram(current, edges)[0] / len(current), 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


@dataclass
class DriftReport:
    task: str
    score_psi: float
    level: str
    reference: dict
    current: dict


class DriftMonitor:
    SCORE_FIELD = {"face_match": "score", "liveness": "pad_live_score"}

    def __init__(self, log_path: Path):
        self.log_path = log_path

    def _rows(self, task: str, model_version: Optional[str]) -> list[dict]:
        if not self.log_path.is_file():
            return []
        rows = [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [r for r in rows if r.get("task", "face_match") == task]
        return [r for r in rows if not model_version or r.get("model_version") == model_version]

    @staticmethod
    def _summary(rows: list[dict]) -> dict:
        n = max(len(rows), 1)
        return {"n": len(rows), "reason_mix": {k: v / n for k, v in Counter(r.get("reason_code") for r in rows).items()}}

    def report(self, task: str = "face_match", reference_days: float = 28, current_days: float = 7,
               model_version: Optional[str] = None, now: Optional[float] = None) -> DriftReport:
        now = now or time.time()
        cur_start = now - current_days * 86400
        ref_start = cur_start - reference_days * 86400
        rows = self._rows(task, model_version)
        ref = [r for r in rows if ref_start <= r["ts"] < cur_start]
        cur = [r for r in rows if r["ts"] >= cur_start]
        field = self.SCORE_FIELD[task]

        def scores(rs):
            return np.array([r[field] for r in rs if r.get(field) is not None], dtype=float)

        value = psi(scores(ref), scores(cur))
        level = "alert" if value >= PSI_ALERT else "warn" if value >= PSI_WARN else "ok"
        return DriftReport(task, value, level, self._summary(ref), self._summary(cur))
