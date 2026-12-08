
from __future__ import annotations

import hashlib
from typing import Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from liveness_service.core.image import rgb_to_luma
from liveness_service.core.types import FaceBox


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 16) -> int:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    return int((h1 ^ h2).bit_count())


def frame_motion_stats(crop_a: Image.Image, crop_b: Image.Image) -> Tuple[float, float]:
    a = np.asarray(crop_a.resize((112, 112), Image.Resampling.BILINEAR), dtype=np.float32)
    b = np.asarray(crop_b.resize((112, 112), Image.Resampling.BILINEAR), dtype=np.float32)
    diff = np.abs(a - b)
    return float(np.mean(diff)), float(np.percentile(diff, 95))


def appearance_similarity(crop_a: Image.Image, crop_b: Image.Image) -> float:
    def _hist(im: Image.Image) -> np.ndarray:
        arr = np.asarray(im.resize((96, 96), Image.Resampling.BILINEAR), dtype=np.uint8)
        inner = arr[14:82, 14:82, :]
        feats = [np.histogram(inner[:, :, ch], bins=16, range=(0, 256))[0].astype(np.float32) for ch in range(3)]
        vec = np.concatenate(feats)
        return vec / max(float(np.linalg.norm(vec)), 1e-6)

    return float(np.dot(_hist(crop_a), _hist(crop_b)))


def background_luminance(full_img: Image.Image, box: Optional[FaceBox]) -> float:
    arr = np.asarray(full_img.resize((160, 120), Image.Resampling.BILINEAR), dtype=np.float32)
    luma = rgb_to_luma(arr)
    if box is None:
        return float(np.mean(luma))
    sx = 160.0 / max(full_img.width, 1)
    sy = 120.0 / max(full_img.height, 1)
    mask = np.ones_like(luma, dtype=bool)
    x1, y1 = max(0, int(box.x * sx)), max(0, int(box.y * sy))
    x2, y2 = min(160, int((box.x + box.width) * sx)), min(120, int((box.y + box.height) * sy))
    mask[y1:y2, x1:x2] = False
    return float(np.mean(luma[mask])) if mask.any() else float(np.mean(luma))


def pose_pixel_delta(neutral_crop: Image.Image, action_crop: Image.Image) -> float:
    a = rgb_to_luma(np.asarray(neutral_crop.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32))
    b = rgb_to_luma(np.asarray(action_crop.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32))
    return float(np.mean(np.abs(b[12:52, 8:56] - a[12:52, 8:56])))


def find_within_session_duplicate(
    hashes_sha: Sequence[str],
    hashes_d: Sequence[int],
    crops: Sequence[Image.Image],
    dhash_limit: int = 3,
) -> Optional[dict]:
    for i in range(len(hashes_d)):
        for j in range(i + 1, len(hashes_d)):
            d_dist = hamming_distance(hashes_d[i], hashes_d[j])
            mad, p95 = frame_motion_stats(crops[i], crops[j])
            if hashes_sha[i] == hashes_sha[j] or (d_dist <= dhash_limit and mad < 0.8 and p95 < 3.0):
                return {"frame_pair": [i, j], "dhash_distance": d_dist, "pair_mad": round(mad, 2), "pair_p95": round(p95, 2)}
    return None


def check_motion_and_continuity(
    expected_challenges: Sequence[str],
    pose_challenges: Sequence[str],
    neutral_img: Image.Image,
    neutral_crop: Image.Image,
    neutral_box: Optional[FaceBox],
    step_imgs: Sequence[Image.Image],
    step_crops: Sequence[Image.Image],
    step_boxes: Sequence[Optional[FaceBox]],
) -> Tuple[Optional[Tuple[str, dict]], list, list, list]:
    neutral_bg = background_luminance(neutral_img, neutral_box)
    motions, bg_jumps, sims = [], [], []
    for idx, (code, s_im, s_cr, s_bx) in enumerate(zip(expected_challenges, step_imgs, step_crops, step_boxes, strict=True)):
        mad, p95 = frame_motion_stats(neutral_crop, s_cr)
        motions.append({"mad": round(mad, 2), "p95": round(p95, 2)})
        too_static = (mad < 2.8 and p95 < 10.0) if code in pose_challenges else (mad < 1.2 and p95 < 5.0)
        if too_static:
            return ("STATIC_PHOTO_DETECTED", {"step_index": idx, "mad": round(mad, 2), "p95": round(p95, 2)}), motions, bg_jumps, sims
        jump = abs(background_luminance(s_im, s_bx) - neutral_bg)
        bg_jumps.append(round(jump, 2))
        if jump > 65.0:
            return ("LIGHTING_DISCONTINUITY", {"step_index": idx, "bg_luma_jump": round(jump, 2)}), motions, bg_jumps, sims
        sim = appearance_similarity(neutral_crop, s_cr)
        sims.append(round(sim, 3))
        if sim < 0.58:
            return ("FACE_CONSISTENCY_FAILED", {"step_index": idx, "appearance_sim": round(sim, 3)}), motions, bg_jumps, sims
    return None, motions, bg_jumps, sims

