"""Biometric evaluation metrics (ISO/IEC 19795-1 for matching, ISO/IEC 30107-3 for PAD).

Conventions: higher score = more similar (matching) or more live (PAD). A pair is accepted when score >= t.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class OperatingPoint:
    threshold: float
    fmr: float
    fnmr: float


def rates_at(genuine: np.ndarray, impostor: np.ndarray, threshold: float) -> OperatingPoint:
    fnmr = float(np.mean(genuine < threshold)) if len(genuine) else float("nan")
    fmr = float(np.mean(impostor >= threshold)) if len(impostor) else float("nan")
    return OperatingPoint(threshold, fmr, fnmr)


def det_curve(genuine: np.ndarray, impostor: np.ndarray) -> List[OperatingPoint]:
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    return [rates_at(genuine, impostor, float(t)) for t in thresholds]


def threshold_for_fmr(impostor: np.ndarray, target_fmr: float) -> float:
    """Smallest threshold whose FMR does not exceed target_fmr."""
    if len(impostor) == 0:
        raise ValueError("No impostor scores")
    s = np.sort(impostor)[::-1]
    allowed = int(np.floor(target_fmr * len(s)))  # impostors we may accept
    if allowed >= len(s):
        return float(s[-1])
    return float(np.nextafter(s[allowed], np.inf))


def fnmr_at_fmr(genuine: np.ndarray, impostor: np.ndarray, target_fmr: float) -> OperatingPoint:
    return rates_at(genuine, impostor, threshold_for_fmr(impostor, target_fmr))


def eer(genuine: np.ndarray, impostor: np.ndarray) -> OperatingPoint:
    curve = det_curve(genuine, impostor)
    best = min(curve, key=lambda p: abs(p.fmr - p.fnmr))
    return best


def min_measurable_fmr(n_impostor: int) -> float:
    """With N impostor comparisons, the smallest FMR you can claim with any confidence (rule of 3)."""
    return 3.0 / n_impostor if n_impostor else float("nan")


def slice_rates(records: Sequence[Mapping], slice_key: str, threshold: float) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for value in sorted({str(r.get(slice_key)) for r in records if r.get(slice_key) not in (None, "")}):
        rows = [r for r in records if str(r.get(slice_key)) == value and r.get("score") is not None]
        g = np.array([r["score"] for r in rows if r["label"] == 1], dtype=float)
        i = np.array([r["score"] for r in rows if r["label"] == 0], dtype=float)
        p = rates_at(g, i, threshold)
        out[value] = {"n_genuine": int(len(g)), "n_impostor": int(len(i)), "fnmr": p.fnmr, "fmr": p.fmr}
    return out


def max_gap(slices: Dict[str, Dict[str, float]], metric: str, min_n: int = 30) -> float:
    """Largest difference in a metric between slices with enough samples to compare."""
    count_key = "n_genuine" if metric == "fnmr" else "n_impostor"
    vals = [v[metric] for v in slices.values() if v[count_key] >= min_n and np.isfinite(v[metric])]
    return float(max(vals) - min(vals)) if len(vals) >= 2 else 0.0


# PAD metrics
def apcer_bpcer(live_scores: np.ndarray, attack_scores: Mapping[str, Iterable[float]], threshold: float) -> Dict:
    """APCER per attack instrument species (worst one is reported) and BPCER, at a live-score threshold."""
    per_species = {k: float(np.mean(np.asarray(list(v), dtype=float) >= threshold)) for k, v in attack_scores.items()}
    return {
        "threshold": threshold,
        "apcer_max": max(per_species.values()) if per_species else float("nan"),
        "apcer_per_species": per_species,
        "bpcer": float(np.mean(live_scores < threshold)) if len(live_scores) else float("nan"),
    }


def bpcer_at_apcer(live_scores: np.ndarray, attack_scores: Mapping[str, Iterable[float]], target_apcer: float) -> Dict:
    """Lowest threshold where every attack species meets target APCER, and the BPCER it costs."""
    worst = np.concatenate([np.asarray(list(v), dtype=float) for v in attack_scores.values()])
    t = threshold_for_fmr(worst, target_apcer)
    for v in attack_scores.values():  # tighten until the worst species also meets the target
        t = max(t, threshold_for_fmr(np.asarray(list(v), dtype=float), target_apcer))
    return apcer_bpcer(live_scores, attack_scores, t)
