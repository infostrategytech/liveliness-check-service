"""Builds tests/parity/rule_cases.json: inputs and the Python answers for every rule the browser re-implements.

Run `python -m tests.parity.generate_cases` after changing a rule or a default threshold, then make web/js/rules.js
agree (tests/js/rules.test.mjs checks it against this file).
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from liveness_service.core.types import QualityConfig
from liveness_service.pipelines.frame_assessment.head_pose import (
    RIGID_CANONICAL_POINTS,
    average_quaternions,
    challenge_pose,
    estimate_pose,
    estimate_pose_with_quaternion,
    relative_challenge_pose,
)
from liveness_service.pipelines.frame_assessment.positioning import DEFAULT_POSITIONING, assess_position
from liveness_service.pipelines.quality.metrics import laplacian_variance, quality_flags

OUT = Path(__file__).with_name("rule_cases.json")
FRAMES = [(640, 480), (480, 640), (1280, 720), (720, 1280), (1920, 1080), (1080, 1920), (320, 240), (2048, 1536)]


def pattern(name: str, size: int) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    if name == "ramp":
        return (3 * x + 5 * y) % 256
    if name == "checker":
        return np.where(((x // 4) + (y // 4)) % 2 == 1, 255.0, 0.0)
    if name == "wave":
        return 128 + 100 * np.sin(x / 5) * np.cos(y / 7)
    if name == "flat":
        return np.full((size, size), 140.0)
    raise ValueError(name)


def positioning_cases():
    cases = []
    for width, height in FRAMES:
        short = min(width, height)
        for ratio in (0.1, 0.2, 0.24, 0.26, 0.4, 0.6, 0.74, 0.76, 0.9):
            for cx, cy in ((0.5, 0.5), (0.6, 0.5), (0.5, 0.66), (0.67, 0.5), (0.1, 0.5), (0.5, 0.95)):
                w = ratio * short
                h = w * 1.15
                box = {"x": cx * width - w / 2, "y": cy * height - h / 2, "width": w, "height": h}
                code = assess_position(SimpleNamespace(**box), width, height)
                cases.append({"box": box, "frame": [width, height], "expected": code})
    cases.append({"box": {"x": 10, "y": 10, "width": 0, "height": 50}, "frame": [640, 480],
                  "expected": assess_position(SimpleNamespace(x=10, y=10, width=0, height=50), 640, 480)})
    return cases


def quality_cases():
    rng = np.random.default_rng(7)
    cfg = QualityConfig()
    cases = []
    edges = [(cfg.min_face_px, cfg.min_sharpness, cfg.min_face_brightness, 0),
             (cfg.min_face_px - 1, cfg.min_sharpness - 0.01, cfg.max_face_brightness + 0.01, 0),
             (200, 100, 100, 100 + cfg.max_backlight_diff + 0.5), (200, 100, 104.9, 180)]
    for _ in range(200):
        edges.append((float(rng.uniform(20, 400)), float(rng.uniform(0, 300)), float(rng.uniform(0, 255)),
                      float(rng.uniform(0, 255))))
    for face_min_side, sharpness, face_b, bg_b in edges:
        cases.append({"metrics": {"faceMinSide": face_min_side, "sharpness": sharpness, "faceBrightness": face_b,
                                  "bgBrightness": bg_b},
                      "expected": quality_flags(face_min_side, sharpness, face_b, bg_b, cfg)})
    return cases


def pose_matrix(yaw: float, pitch: float, roll: float, scale: float, t) -> np.ndarray:
    y, p, r = np.radians([yaw, pitch, roll])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    m = np.eye(4)
    m[:3, :3] = scale * (rz @ ry @ rx)
    m[:3, 3] = t
    return m


def pose_cases():
    rng = np.random.default_rng(11)
    cases = []
    for _ in range(60):
        yaw, pitch, roll = rng.uniform(-40, 40), rng.uniform(-35, 35), rng.uniform(-25, 25)
        m = pose_matrix(yaw, pitch, roll, rng.uniform(0.8, 1.3), [rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-70, -30)])
        cases.append({"matrix_row_major": [round(float(v), 9) for v in m.reshape(-1)],
                      "raw": estimate_pose(m), "challenge": challenge_pose(estimate_pose(m))})
    return cases


def landmark_pose_cases():
    rng = np.random.default_rng(17)
    max_id = max(i for i, _ in RIGID_CANONICAL_POINTS) + 1
    cases = []
    base_m = pose_matrix(-5.0, 22.0, 18.0, 1.0, [0, 0, 0])[:3, :3]
    base_pts = [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(max_id)]
    for idx, pt in RIGID_CANONICAL_POINTS:
        rot = base_m @ np.array(pt, dtype=np.float64)
        base_pts[idx] = {"x": float(0.5 + rot[0] / 40.0), "y": float(0.5 - rot[1] / 30.0), "z": float(-rot[2] / 40.0)}
    _, q_base = estimate_pose_with_quaternion(base_pts, 1280, 720)
    q_avg = list(average_quaternions([q_base, q_base]))
    for w, h in ((1280, 720), (720, 1280), (960, 720), (720, 720)):
        for _ in range(6):
            yaw, pitch, roll = rng.uniform(-35, 35), rng.uniform(-30, 30), rng.uniform(-25, 25)
            rmat = pose_matrix(yaw, pitch, roll, 1.0, [0, 0, 0])[:3, :3]
            scale = float(rng.uniform(10.0, 22.0))
            cx, cy = float(rng.uniform(0.25, 0.75)), float(rng.uniform(0.25, 0.75))
            pts = [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(max_id)]
            sparse = []
            for idx, pt in RIGID_CANONICAL_POINTS:
                rot = rmat @ np.array(pt, dtype=np.float64) * scale
                p = {"x": round(cx + float(rot[0]) / w, 7),
                     "y": round(cy - float(rot[1]) / h, 7),
                     "z": round(-float(rot[2]) / w, 7)}
                pts[idx] = p
                sparse.append([idx, p["x"], p["y"], p["z"]])
            raw, q = estimate_pose_with_quaternion(pts, w, h)
            cases.append({
                "frame": [w, h],
                "sparse_landmarks": sparse,
                "max_id": max_id,
                "raw": raw,
                "challenge": challenge_pose(raw),
                "q": q,
                "q_base": [round(v, 6) for v in q_avg],
                "relative": relative_challenge_pose(q_avg, q),
            })
    return cases


def build() -> dict:
    return {
        "positioning_defaults": asdict(DEFAULT_POSITIONING),
        "quality_defaults": {k: v for k, v in asdict(QualityConfig()).items()},
        "positioning": positioning_cases(),
        "quality": quality_cases(),
        "laplacian": [{"pattern": p, "size": s, "expected": laplacian_variance(pattern(p, s))}
                      for p in ("ramp", "checker", "wave", "flat") for s in (16, 112)],
        "pose": pose_cases(),
        "landmark_pose": landmark_pose_cases(),
        "luma": [{"rgb": rgb, "expected": 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]}
                 for rgb in ([0, 0, 0], [255, 255, 255], [200, 30, 90], [12, 250, 7])],
    }


def dumps(data: dict) -> str:
    return json.dumps(data, indent=1, sort_keys=True, allow_nan=False) + "\n"


if __name__ == "__main__":
    OUT.write_text(dumps(build()), encoding="utf-8")
    print(f"wrote {OUT}")
