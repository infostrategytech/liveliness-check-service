
from __future__ import annotations

from typing import List, Optional

import numpy as np
from PIL import Image

from app.schemas.liveness import FaceBox, QualityConfig, QualityReport
from app.utils.face_crop import IMG_SIZE
from app.utils.image_processing import rgb_to_luma


def laplacian_sharpness(crop_112: Image.Image) -> float:
    gray = rgb_to_luma(np.asarray(crop_112, dtype=np.float32))
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def assess_frame_quality(
    full_img: Image.Image,
    crop_112: Image.Image,
    box: Optional[FaceBox] = None,
    cfg: QualityConfig = QualityConfig(),
) -> QualityReport:
    full_luma = rgb_to_luma(np.asarray(full_img, dtype=np.float32))
    face_luma = rgb_to_luma(np.asarray(crop_112, dtype=np.float32))

    # Ignore the corners because they can contain the background instead of skin.
    m = int(IMG_SIZE * 0.15)
    face_brightness = float(np.mean(face_luma[m : IMG_SIZE - m, m : IMG_SIZE - m]))

    if box is not None:
        h, w = full_luma.shape
        mask = np.ones((h, w), dtype=bool)
        x1, y1 = max(0, int(box.x)), max(0, int(box.y))
        x2, y2 = min(w, int(box.x + box.width)), min(h, int(box.y + box.height))
        mask[y1:y2, x1:x2] = False
        bg_brightness = float(np.mean(full_luma[mask])) if mask.any() else face_brightness
        face_min_side = float(min(box.width, box.height))
    else:
        bg_brightness = float(np.mean(full_luma))
        face_min_side = float(min(full_img.width, full_img.height))

    backlight_diff = bg_brightness - face_brightness
    sharpness = laplacian_sharpness(crop_112)

    flags: List[str] = []
    if face_min_side < cfg.min_face_px:
        flags.append("FACE_TOO_SMALL")
    if sharpness < cfg.min_sharpness:
        flags.append("IMAGE_BLURRY")
    if face_brightness < cfg.min_face_brightness:
        flags.append("LOW_LIGHT")
    elif face_brightness > cfg.max_face_brightness:
        flags.append("OVEREXPOSED")
    if backlight_diff > cfg.max_backlight_diff and face_brightness < cfg.backlight_face_ceiling:
        flags.append("EXCESSIVE_BACKLIGHT")

    return QualityReport(
        suitable=(len(flags) == 0),
        flags=flags,
        face_min_side_px=round(face_min_side, 1),
        sharpness=round(sharpness, 2),
        face_brightness=round(face_brightness, 2),
        bg_brightness=round(bg_brightness, 2),
        backlight_diff=round(backlight_diff, 2),
    )
