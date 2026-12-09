
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from PIL import Image

from liveness_service.core.types import FaceBox

IMG_SIZE = 112
DEFAULT_MARGIN = 1.45
DEFAULT_FOREHEAD_SHIFT = 0.06


def compute_square_crop_coords(
    box: FaceBox,
    margin: float = DEFAULT_MARGIN,
    forehead_shift: float = DEFAULT_FOREHEAD_SHIFT,
) -> Tuple[int, int, int, int]:
    cx = box.x + box.width * 0.5
    cy = box.y + box.height * 0.5 - forehead_shift * box.height
    side = max(box.width, box.height) * margin
    half = side * 0.5
    x1 = int(round(cx - half))
    y1 = int(round(cy - half))
    side_int = max(1, int(round(side)))
    return x1, y1, x1 + side_int, y1 + side_int


def crop_face_square_padded(
    img: Image.Image,
    box: Optional[FaceBox] = None,
    margin: float = DEFAULT_MARGIN,
    forehead_shift: float = DEFAULT_FOREHEAD_SHIFT,
    pad_mode: str = "edge",
) -> Image.Image:
    arr = np.asarray(img, dtype=np.uint8)
    h, w = arr.shape[:2]

    if box is None:
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        return Image.fromarray(arr[y1 : y1 + side, x1 : x1 + side], mode="RGB")

    x1, y1, x2, y2 = compute_square_crop_coords(box, margin=margin, forehead_shift=forehead_shift)
    pad_l, pad_t = max(0, -x1), max(0, -y1)
    pad_r, pad_b = max(0, x2 - w), max(0, y2 - h)

    if pad_l or pad_t or pad_r or pad_b:
        kwargs = {"mode": "edge"} if pad_mode == "edge" else {"mode": "constant", "constant_values": 0}
        arr = np.pad(arr, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), **kwargs)
        x1 += pad_l
        x2 += pad_l
        y1 += pad_t
        y2 += pad_t

    return Image.fromarray(arr[y1:y2, x1:x2], mode="RGB")


def resize_and_to_nchw(crop: Image.Image, size: int = IMG_SIZE) -> Tuple[Image.Image, np.ndarray]:
    crop_resized = crop.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(crop_resized, dtype=np.float32) / 255.0
    tensor = np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, :, :, :], dtype=np.float32)
    return crop_resized, tensor
