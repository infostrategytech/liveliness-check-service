"""Temporal verifier for server-derived capture traces.

Each challenge trace must show, in order: a stable neutral baseline, the movement held long enough, and a
return to neutral. Pose metrics are judged relative to the user's own baseline, so a slightly tilted resting
head does not fail or pass a challenge on its own.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from liveness_service.pipelines.frame_assessment.head_pose import average_quaternions, relative_challenge_pose
from liveness_service.pipelines.liveness.catalog import CHALLENGE_CATALOG

POSE_METRICS = ("yaw", "pitch")
TraceResult = Tuple[bool, str, Dict[str, Any]]


@dataclass(frozen=True)
class TraceRules:
    neutral_samples: int = 3
    min_neutral_span_ms: float = 150.0
    max_gap_ms: float = 500.0
    # Resting angle allowance: phones held low or high monitor webcams can legitimately pitch 25-35 deg;
    # challenges are judged relative to the user's resting 3D orientation (SO(3)).
    max_pose_baseline_deg: float = 30.0
    max_pitch_baseline_deg: float = 40.0
    max_pose_baseline_spread_deg: float = 8.5
    default_hold_ms: float = 300.0
    hold_ms: Mapping[str, float] = field(default_factory=lambda: {"BLINK": 0.0, "OPEN_MOUTH": 160.0})
    min_target_frames: Mapping[str, int] = field(default_factory=lambda: {"BLINK": 1})
    default_target_frames: int = 2


class CaptureTraceVerifier:
    def __init__(self, rules: TraceRules = TraceRules(), catalog: Mapping[str, Dict[str, Any]] = CHALLENGE_CATALOG):
        self.rules = rules
        self.catalog = catalog

    def evaluate(self, code: str, trace: Sequence[Dict[str, Any]]) -> TraceResult:
        r = self.rules
        spec = self.catalog[code]
        metric = spec["metric"]
        hold_ms = r.hold_ms.get(code, r.default_hold_ms)
        need_frames = r.min_target_frames.get(code, r.default_target_frames)
        head_turn = code in HEAD_TURN_CHALLENGES
        if head_turn:
            need_frames = max(3, need_frames)
        details: Dict[str, Any] = {"metric": metric, "required_hold_ms": hold_ms, "phase": "CALIBRATE_NEUTRAL",
                                   "samples": len(trace)}

        if len(trace) < r.neutral_samples:
            return False, "INSUFFICIENT_TRACE", details
        try:
            times = [float(s["t_ms"]) for s in trace]
            values = [float(s[metric]) for s in trace]
            faces = [int(s["face_count"]) for s in trace]
        except (KeyError, TypeError, ValueError):
            return False, "INSUFFICIENT_TRACE", details
        if (not all(math.isfinite(v) for v in times + values) or times[0] < 0
                or any(b <= a for a, b in zip(times, times[1:], strict=False))):
            return False, "INVALID_TIMESTAMPS", details
        if any(f != 1 for f in faces):
            return False, "INVALID_FACE_COUNT", details

        max_gap = r.head_turn_max_gap_ms if head_turn else r.max_gap_ms
        details["max_gap_ms"] = max_gap
        n = r.neutral_samples
        if head_turn:
            # Mobile clients can deliver three frames before the calibration window has elapsed.
            while n <= len(times) and times[n - 1] - times[0] < r.min_neutral_span_ms:
                n += 1
            if n > len(times):
                return False, "INSUFFICIENT_TRACE", details
        head = values[:n]
        baseline = median(head)
        details["baseline"] = round(baseline, 3)
        if code == "BLINK":
            details["neutral_timestamps_ms"] = times[:n]
            details["neutral_blink_scores"] = head
        if any(b - a > max_gap for a, b in zip(times[:n], times[1:n], strict=False)):
            return False, "FRAME_GAP_TOO_LARGE" if head_turn else "NEUTRAL_NOT_STABLE", details
        if times[n - 1] - times[0] < r.min_neutral_span_ms:
            return False, "NEUTRAL_NOT_STABLE", details
        is_pose = metric in POSE_METRICS
        if is_pose:
            base_limit = r.max_pitch_baseline_deg if metric == "pitch" else r.max_pose_baseline_deg
            if abs(baseline) > base_limit:
                return False, "NEUTRAL_NOT_STABLE", details
            quats = [s.get("pose_q") for s in trace]
            if all(isinstance(q, (list, tuple)) and len(q) == 4 for q in quats):
                try:
                    q_base = average_quaternions(quats[:n])
                    values = [relative_challenge_pose(q_base, q)[metric] for q in quats]
                except (TypeError, ValueError):
                    return False, "NEUTRAL_NOT_STABLE", details
                if max(values[:n]) - min(values[:n]) > r.max_pose_baseline_spread_deg:
                    return False, "NEUTRAL_NOT_STABLE", details
            else:
                if max(head) - min(head) > r.max_pose_baseline_spread_deg:
                    return False, "NEUTRAL_NOT_STABLE", details
                values = [v - baseline for v in values]
        elif max(head) > spec["neutral_max"]:
            return False, "NEUTRAL_NOT_STABLE", details

        negative = spec["direction"] == "negative"
        details.update(phase="WAIT_FOR_MOVEMENT",
                       peak=round(min(values) if negative else max(values), 3),
                       relative_value=round(values[-1], 3),
                       signed_target=-spec["threshold"] if negative else spec["threshold"],
                       values=[round(v, 3) for v in values])

        start, count, held = None, 0, False
        for i in range(n, len(values)):
            v, t = values[i], times[i]
            if t - times[i - 1] > max_gap:
                return False, "FRAME_GAP_TOO_LARGE", details
            on_target = v <= -spec["threshold"] if negative else v >= spec["threshold"]
            neutral = abs(v) <= spec["neutral_max"] if is_pose else v <= spec["neutral_max"]
            if held:
                if neutral:
                    details["phase"] = "COMPLETED"
                    return True, "STEP_VERIFIED", details
                continue
            if on_target:
                if start is None:
                    start, count = t, 0
                count += 1
                details.update(phase="HOLD_TARGET", hold_ms=t - start, valid_frames=count)
                if t - start >= hold_ms and count >= need_frames:
                    held = True
                    details["phase"] = "RETURN_TO_NEUTRAL"
            else:
                start, count = None, 0
                details["phase"] = "WAIT_FOR_MOVEMENT"
        return False, ("RETURN_TO_NEUTRAL" if held else "CHALLENGE_NOT_HELD"), details

    def instruction(self, code: str, reason: str, details: Dict[str, Any]) -> str:
        """User-facing guidance for the current state of a trace."""
        spec = self.catalog[code]
        phase = details.get("phase")
        if reason == "STEP_VERIFIED":
            return "Movement confirmed."
        if code in HEAD_TURN_CHALLENGES and reason == "FRAME_GAP_TOO_LARGE":
            return "Camera frames are arriving too far apart. Face the camera while the turn restarts."
        if reason in ("NEUTRAL_NOT_STABLE", "FRAME_GAP_TOO_LARGE", "INSUFFICIENT_TRACE") or phase == "CALIBRATE_NEUTRAL":
            return "Look straight at the camera and relax your face."
        if phase == "RETURN_TO_NEUTRAL":
            return "Good! Look straight at the camera and relax your face."
        if phase == "HOLD_TARGET":
            return "Good! Keep holding that position."
        if spec["metric"] in POSE_METRICS:
            signed = details.get("relative_value", 0.0) * (-1 if spec["direction"] == "negative" else 1)
            if signed < -spec["neutral_max"]:
                return spec["instruction"] + " (the other way)."
            if signed > spec["neutral_max"]:
                return spec["instruction"] + " a little further."
        return spec["instruction"] + "."


DEFAULT_VERIFIER = CaptureTraceVerifier()


def evaluate_capture_trace(code: str, trace: List[Dict[str, Any]]) -> TraceResult:
    return DEFAULT_VERIFIER.evaluate(code, trace)
