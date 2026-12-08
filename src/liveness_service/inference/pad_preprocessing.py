from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from PIL import Image

from liveness_service.core.image import rgb_to_luma
from liveness_service.core.types import FaceBox


def pad_crop_bgr_nchw(
    rgb_img: Image.Image,
    box: Optional[FaceBox],
    scale: float,
    out_size: int = 80,
) -> np.ndarray:
    """Prepare a face crop using the input format expected by MiniFASNet."""
    src_w, src_h = rgb_img.width, rgb_img.height
    if box is None:
        x, y, bw, bh = 0.0, 0.0, float(src_w), float(src_h)
    else:
        x, y, bw, bh = box.x, box.y, max(1.0, box.width), max(1.0, box.height)

    eff_scale = min((src_h - 1) / bh, (src_w - 1) / bw, scale)
    new_w, new_h = bw * eff_scale, bh * eff_scale
    cx, cy = x + bw * 0.5, y + bh * 0.5

    x1 = max(0, int(cx - new_w * 0.5))
    y1 = max(0, int(cy - new_h * 0.5))
    x2 = min(src_w, int(cx + new_w * 0.5) + 1)
    y2 = min(src_h, int(cy + new_h * 0.5) + 1)

    cropped = rgb_img.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))
    resized = cropped.resize((out_size, out_size), Image.Resampling.BILINEAR)

    rgb_arr = np.asarray(resized, dtype=np.float32)          # HWC RGB in [0, 255]
    bgr_arr = rgb_arr[:, :, ::-1]                             # HWC BGR in [0, 255]
    return np.ascontiguousarray(np.transpose(bgr_arr, (2, 0, 1))[None, :, :, :], dtype=np.float32)


def auxiliary_spoof_forensics(rgb_img: Image.Image, box: Optional[FaceBox]) -> Dict[str, float]:
    """Calculate frequency and saturation diagnostics for a face crop."""
    crop = rgb_img
    if box is not None:
        x1, y1 = max(0, int(box.x)), max(0, int(box.y))
        x2, y2 = min(rgb_img.width, int(box.x + box.width)), min(rgb_img.height, int(box.y + box.height))
        if x2 > x1 + 8 and y2 > y1 + 8:
            crop = rgb_img.crop((x1, y1, x2, y2))

    luma = rgb_to_luma(np.asarray(crop.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32))
    luma_centered = luma - float(np.mean(luma))
    mag = np.abs(np.fft.fftshift(np.fft.fft2(luma_centered)))
    yy, xx = np.ogrid[:64, :64]
    dist = np.hypot(xx - 32.0, yy - 32.0)
    high_energy = float(np.sum(mag[dist >= 16.0]))
    total_energy = float(np.sum(mag)) + 1e-6
    specular_ratio = float(np.mean(luma >= 248.0))
    return {
        "high_freq_energy_ratio": round(high_energy / total_energy, 4),
        "specular_clip_ratio": round(specular_ratio, 4),
    }
