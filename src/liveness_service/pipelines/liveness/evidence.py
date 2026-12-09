"""Server-derived challenge evidence: rebuild every challenge trace from the uploaded frames.

The client sends, per challenge, a burst of timestamped frames. The server measures the movement in each frame
itself, runs the capture-trace state machine and picks the peak frame of each challenge for the downstream
integrity, occlusion and PAD checks. Client-side numbers are never trusted in this mode.

Speed: this is the slowest step of a liveness check, so it is built for it.
  * Challenge frames go through the landmarker only (it finds the face itself), not the full frame assessment.
    Only the neutral frame and the chosen peak frames get the full checks.
  * Each challenge is measured on its own worker with its own landmarker, in parallel.
  * A challenge stops reading frames as soon as its movement is confirmed.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from queue import Queue
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from liveness_service.core.image import decode_camera_frame
from liveness_service.pipelines.frame_assessment.head_pose import estimate_pose, estimate_pose_with_quaternion
from liveness_service.pipelines.liveness.catalog import CHALLENGE_CATALOG
from liveness_service.pipelines.liveness.movement import MovementUnavailable, measure_movement
from liveness_service.pipelines.liveness.state_machine import DEFAULT_VERIFIER, CaptureTraceVerifier

logger = logging.getLogger(__name__)

TimedFrame = Tuple[float, bytes]
# Blur or a clipped face box can be retried; other reasons reject the challenge.
SKIPPABLE = {"NO_FACE", "FACE_OUT_OF_FRAME", "FACE_NOT_CENTERED", "IMAGE_BLURRY", "LANDMARKS_UNAVAILABLE",
             "POSE_UNAVAILABLE", "LOW_LIGHT", "OVEREXPOSED", "FACE_TOO_FAR", "FACE_TOO_CLOSE"}


# Verdicts more frames cannot change (they depend on the first samples or on an order already broken).
TERMINAL = {"NEUTRAL_NOT_STABLE", "INVALID_TIMESTAMPS", "INVALID_FACE_COUNT", "FRAME_GAP_TOO_LARGE"}


class ChallengeEvidenceError(ValueError):
    def __init__(self, reason: str, message: str, diagnostics: Dict[str, Any] | None = None):
        super().__init__(message)
        self.reason = reason
        self.diagnostics = diagnostics or {}


@dataclass
class DerivedEvidence:
    step_frames: List[bytes]
    telemetry: Dict[str, Any]
    neutral_assessment: Dict[str, Any]
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    timings_ms: Dict[str, float] = field(default_factory=dict)


@dataclass
class StepEvidence:
    """One measured challenge: the chosen peak frame, its face box, the derived trace and diagnostics."""
    frame: bytes
    box: Dict[str, float]
    trace: List[Dict[str, Any]]
    diagnostics: Dict[str, Any]


@dataclass
class FrameReading:
    """One challenge frame: OK with a movement sample and face box, SKIP (unusable, retryable) or FAIL."""
    status: str
    reason: str = "OK"
    sample: Optional[Dict[str, float]] = None
    box: Optional[Dict[str, float]] = None


class AssessorMeasurer:
    """Full frame assessment per frame. Slower; used when no landmarker pool is configured, and in tests."""

    def __init__(self, frame_assessor):
        self.frame_assessor = frame_assessor

    def measure(self, image) -> FrameReading:
        a = self.frame_assessor.analyze(image)
        if a["status"] != "OK":
            reason = a.get("reason_code") or "LANDMARKS_UNAVAILABLE"
            return FrameReading("SKIP" if reason in SKIPPABLE else "FAIL", reason)
        try:
            return FrameReading("OK", sample=measure_movement(a), box=a["face"]["box"])
        except MovementUnavailable:
            return FrameReading("SKIP", "LANDMARKS_UNAVAILABLE")


class LandmarkerMeasurer:
    """Landmarker only: face count, head pose and blendshapes in one model call (~half the full assessment)."""

    def __init__(self, landmarker):
        self.landmarker = landmarker

    def measure(self, image) -> FrameReading:
        rgb = np.asarray(image, dtype=np.uint8)
        res = self.landmarker.extract(rgb)
        n = len(res.face_landmarks)
        if n == 0:
            return FrameReading("SKIP", "NO_FACE")
        if n > 1:
            return FrameReading("FAIL", "MULTIPLE_FACES")
        if not res.face_blendshapes:
            return FrameReading("SKIP", "LANDMARKS_UNAVAILABLE")
        h, w = rgb.shape[:2]
        pose, pose_q = None, None
        try:
            pose, pose_q = estimate_pose_with_quaternion(res.face_landmarks[0], w, h)
        except ValueError:
            if res.facial_transformation_matrixes:
                try:
                    pose = estimate_pose(res.facial_transformation_matrixes[0])
                except ValueError:
                    pose = None
        if pose is None:
            return FrameReading("SKIP", "POSE_UNAVAILABLE")
        xs = [p.x for p in res.face_landmarks[0]]
        ys = [p.y for p in res.face_landmarks[0]]
        box = {"x": max(0.0, min(xs) * w), "y": max(0.0, min(ys) * h),
               "width": (max(xs) - min(xs)) * w, "height": (max(ys) - min(ys)) * h}
        assessment = {"head_pose": pose, "pose_q": pose_q, "face_count": 1, "image": {"width": w, "height": h},
                      "landmarks": {"blendshapes": {c.category_name: float(c.score) for c in res.face_blendshapes[0]}}}
        try:
            return FrameReading("OK", sample=measure_movement(assessment), box=box)
        except MovementUnavailable:
            return FrameReading("SKIP", "LANDMARKS_UNAVAILABLE")


class ServerEvidenceBuilder:
    def __init__(self, frame_assessor, verifier: CaptureTraceVerifier = DEFAULT_VERIFIER,
                 max_skipped_ratio: float = 0.3, decode: Callable = decode_camera_frame,
                 measurers: Optional[Sequence[Any]] = None, detector=None):
        """measurers: one per parallel worker (each owns its model; MediaPipe tasks are not thread-safe).
        detector: refines the face box of each chosen peak frame; the landmark box is used without it."""
        self.frame_assessor = frame_assessor
        self.verifier = verifier
        self.max_skipped_ratio = max_skipped_ratio
        self.decode = decode
        self.detector = detector
        self._pool: "Queue[Any]" = Queue()
        for m in (measurers or [AssessorMeasurer(frame_assessor)]):
            self._pool.put(m)
        self._workers = max(1, self._pool.qsize())

    def close(self) -> None:
        while not self._pool.empty():
            m = self._pool.get()
            close = getattr(getattr(m, "landmarker", None), "close", None)
            if callable(close) and isinstance(m, LandmarkerMeasurer):
                close()

    def measure_step(self, idx: int, code: str, group: Sequence[TimedFrame]) -> StepEvidence:
        """Measure one challenge on its own (streamed upload)."""
        return StepEvidence(*self._step(idx, code, group))

    def build(self, neutral: bytes, groups: Sequence[Optional[Sequence[TimedFrame]]], codes: Sequence[str],
              cached: Optional[Dict[int, StepEvidence]] = None) -> DerivedEvidence:
        """groups[i] None means step i was already measured from a streamed upload (taken from cached)."""
        t0 = time.perf_counter()
        cached = cached or {}
        if len(groups) != len(codes):
            raise ChallengeEvidenceError("CHALLENGE_ORDER_MISMATCH", "One frame group is required per challenge")
        base = self.frame_assessor.analyze(self._decode(neutral))
        if base["status"] != "OK":
            raise ChallengeEvidenceError("NEUTRAL_FRAME_UNSUITABLE", base.get("instruction") or "Retake the selfie",
                                         {"reason_code": base["reason_code"]})
        t_neutral = time.perf_counter()

        todo = [i for i, g in enumerate(groups) if g is not None]
        missing = [i for i, g in enumerate(groups) if g is None and i not in cached]
        if missing:
            raise ChallengeEvidenceError("INSUFFICIENT_TRACE", "A challenge step is missing", {"steps": missing})
        results: Dict[int, Tuple] = {i: (cached[i].frame, cached[i].box, cached[i].trace, cached[i].diagnostics)
                                     for i, g in enumerate(groups) if g is None}
        if todo:
            with ThreadPoolExecutor(max_workers=min(self._workers, len(todo))) as ex:
                for i, r in zip(todo, ex.map(lambda i: self._step(i, codes[i], groups[i]), todo), strict=True):
                    results[i] = r
        t_steps = time.perf_counter()

        telemetry: Dict[str, Any] = {"neutral_box": base["face"]["box"], "step_boxes": [], "steps": []}
        selected, diagnostics = [], []
        for i, code in enumerate(codes):
            frame, box, trace, diag = results[i]
            selected.append(frame)
            telemetry["step_boxes"].append(self._refine_box(frame, box))
            telemetry["steps"].append({"code": code, "trace": trace})
            diagnostics.append(diag)
        timings = {"neutral": round((t_neutral - t0) * 1000, 1), "challenges": round((t_steps - t_neutral) * 1000, 1),
                   "peak_boxes": round((time.perf_counter() - t_steps) * 1000, 1),
                   "frames_read": sum(d["frames_read"] for d in diagnostics),
                   "frames_sent": sum(d["frames"] for d in diagnostics), "steps_streamed": len(groups) - len(todo)}
        logger.info("evidence built %s", timings)
        return DerivedEvidence(selected, telemetry, base, diagnostics, timings)

    # ---- one challenge ---------------------------------------------------------------------------
    def _step(self, idx: int, code: str, group: Sequence[TimedFrame]):
        measurer = self._pool.get()
        try:
            return self._measure_group(idx, code, group, measurer)
        finally:
            self._pool.put(measurer)

    def _measure_group(self, idx: int, code: str, group: Sequence[TimedFrame], measurer):
        spec = CHALLENGE_CATALOG[code]
        metric = spec["metric"]
        trace: List[Dict[str, Any]] = []
        candidates: List[Tuple[float, bytes, Dict[str, float]]] = []
        skipped, read = 0, 0
        ok, reason, details = False, "INSUFFICIENT_TRACE", {}
        for t_ms, data in group:
            read += 1
            r = measurer.measure(self._decode(data))
            if r.status == "FAIL":
                raise ChallengeEvidenceError("INVALID_FACE_COUNT" if r.reason == "MULTIPLE_FACES"
                                             else "CHALLENGE_FRAME_UNSUITABLE", "Keep only your face in view",
                                             {"code": code, "t_ms": t_ms, "reason_code": r.reason})
            if r.status == "SKIP":
                skipped += 1
                continue
            trace.append({"t_ms": float(t_ms), **r.sample})
            candidates.append((r.sample[metric], data, r.box))
            # Stop at the first confirmed movement, or as soon as the trace can no longer pass.
            if len(trace) >= self.verifier.rules.neutral_samples:
                ok, reason, details = self.verifier.evaluate(code, trace)
                if ok or reason in TERMINAL:
                    break
        if not ok:
            ok, reason, details = self.verifier.evaluate(code, trace)
        diag = {"step_index": idx, "code": code, "reason": reason, "frames": len(group), "frames_read": read,
                "skipped": skipped, "threshold": spec["threshold"], "direction": spec["direction"], **details}
        if read and skipped / read > self.max_skipped_ratio and not ok:
            raise ChallengeEvidenceError("CHALLENGE_FRAMES_UNUSABLE", "Keep your face clearly in view", diag)
        if not candidates:
            raise ChallengeEvidenceError("INSUFFICIENT_TRACE", "Keep your face clearly in view", diag)
        if not ok:
            raise ChallengeEvidenceError(reason, f"Could not confirm '{spec['short_label']}'", diag)
        pick = min if spec["direction"] == "negative" else max
        rel_values = details.get("values")
        if isinstance(rel_values, list) and len(rel_values) == len(candidates):
            best_i = pick(range(len(rel_values)), key=lambda i: rel_values[i])
            _, frame, box = candidates[best_i]
        else:
            _, frame, box = pick(candidates, key=lambda c: c[0])
        return frame, box, trace, diag

    # ---- helpers ---------------------------------------------------------------------------------
    def _decode(self, data: bytes):
        try:
            return self.decode(data)
        except Exception as exc:
            raise ChallengeEvidenceError("CORRUPT_IMAGE", "Could not read a captured frame") from exc

    def _refine_box(self, frame: bytes, box: Dict[str, float]) -> Dict[str, float]:
        """Detector box for the peak frame, so downstream crops match the passive stage."""
        if self.detector is None:
            return box
        try:
            faces = self.detector.detect(np.asarray(self._decode(frame), dtype=np.uint8))
        except Exception:  # keep the landmark box
            return box
        if len(faces) != 1:
            return box
        b = faces[0].box
        return {"x": b.x, "y": b.y, "width": b.width, "height": b.height}
