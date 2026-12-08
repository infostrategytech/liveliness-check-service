
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

from liveness_service.pipelines.liveness.catalog import CHALLENGE_CATALOG


def evaluate_step_trace(
    challenge_code: str,
    step_trace: Sequence[Dict[str, Any]],
    min_step_duration_ms: float = 220.0,
) -> Tuple[bool, str, Dict[str, Any]]:
    spec = CHALLENGE_CATALOG[challenge_code]
    if not isinstance(step_trace, list) or len(step_trace) < 3:
        return False, "INSUFFICIENT_TRACE", {"samples": len(step_trace) if isinstance(step_trace, list) else 0}

    times = [float(s.get("t_ms", -1)) for s in step_trace]
    if any(t < 0 for t in times) or any(times[i] < times[i - 1] for i in range(1, len(times))):
        return False, "INVALID_TIMESTAMPS", {}

    duration_ms = times[-1] - times[0]
    if duration_ms < min_step_duration_ms:
        return False, "CHALLENGE_TOO_FAST", {"duration_ms": round(duration_ms, 1)}

    if any(int(s.get("face_count", 1)) != 1 for s in step_trace):
        return False, "MULTIPLE_FACES_DURING_CHALLENGE", {}

    metric = spec["metric"]
    direction = spec["direction"]
    threshold = float(spec["threshold"])
    neutral_max = float(spec["neutral_max"])
    hold_frames = int(spec["hold_frames"])

    values = [float(s.get(metric, 0.0)) for s in step_trace]
    peak_val = min(values) if direction == "negative" else max(values)

    def is_neutral(v: float) -> bool:
        return abs(v) <= neutral_max if metric in ("yaw", "pitch") else v <= neutral_max

    def is_target(v: float) -> bool:
        return v <= -threshold if direction == "negative" else v >= threshold

    if spec["kind"] == "pulse":
        phase, target_streak, saw_neutral = 0, 0, False
        for v in values:
            if phase == 0 and is_neutral(v):
                saw_neutral, phase = True, 1
            elif phase == 1:
                target_streak = target_streak + 1 if is_target(v) else 0
                if target_streak >= hold_frames:
                    phase = 2
            elif phase == 2 and is_neutral(v):
                return True, "STEP_VERIFIED", {
                    "metric": metric,
                    "peak": round(peak_val, 3),
                    "duration_ms": round(duration_ms, 1),
                    "samples": len(step_trace),
                }
        return False, "CHALLENGE_TRANSITION_INCOMPLETE", {
            "metric": metric,
            "peak": round(peak_val, 3),
            "saw_neutral": saw_neutral,
            "phase_reached": phase,
        }

    saw_neutral, consec, max_consec = False, 0, 0
    for v in values:
        if not saw_neutral:
            if is_neutral(v):
                saw_neutral = True
        else:
            consec = consec + 1 if is_target(v) else 0
            max_consec = max(max_consec, consec)

    if not saw_neutral or max_consec < hold_frames:
        return False, "CHALLENGE_NOT_HELD", {
            "metric": metric,
            "peak": round(peak_val, 3),
            "saw_neutral": saw_neutral,
            "max_consecutive_frames": max_consec,
            "required_frames": hold_frames,
        }

    return True, "STEP_VERIFIED", {
        "metric": metric,
        "peak": round(peak_val, 3),
        "duration_ms": round(duration_ms, 1),
        "samples": len(step_trace),
    }
