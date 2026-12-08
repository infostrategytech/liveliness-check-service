
from __future__ import annotations

import io
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2
except ImportError:  
    cv2 = None


ImageSource = Union[bytes, bytearray, str, Path, Image.Image, np.ndarray]


def validate_image(image: np.ndarray) -> None:
    if image is None:
        raise ValueError("Image cannot be None.")
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")
    if image.size == 0:
        raise ValueError("Image cannot be empty.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have three colour channels.")
    if image.dtype != np.uint8:
        raise ValueError("Image must have uint8 data type.")


def load_image(image_path: str | Path) -> np.ndarray:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if cv2 is not None:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    else:
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(image_path)).convert("RGB"))
        image = np.ascontiguousarray(rgb[:, :, ::-1], dtype=np.uint8)

    validate_image(image)
    return image


def convert_bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    validate_image(image)
    if cv2 is not None:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(image[:, :, ::-1], dtype=np.uint8)


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    validate_image(image)
    if cv2 is not None:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def get_image_dimensions(image: np.ndarray) -> dict:
    validate_image(image)
    height, width, channels = image.shape
    return {"width": width, "height": height, "channels": channels}


def load_rgb_image(source: ImageSource, bgr: bool = False) -> Image.Image:
    if isinstance(source, (bytes, bytearray)):
        return ImageOps.exif_transpose(Image.open(io.BytesIO(source))).convert("RGB")
    if isinstance(source, (str, Path)):
        return ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("RGB")
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            return Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if bgr:
            arr = arr[:, :, ::-1]
        return Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode="RGB")
    raise TypeError(f"Unsupported image input type: {type(source)}")


def rgb_to_luma(rgb_arr: np.ndarray) -> np.ndarray:
    arr = rgb_arr.astype(np.float32, copy=False)
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def decode_camera_frame(data: bytes, max_pixels: int = 4_000_000) -> Image.Image:
    """Decode a single JPEG/PNG, respecting orientation and pixel limits."""
    with Image.open(io.BytesIO(data)) as image:
        if image.format not in ('JPEG', 'PNG') or getattr(image, 'n_frames', 1) != 1:
            raise ValueError('Expected a single JPEG or PNG image')
        if image.width * image.height > max_pixels:
            raise ValueError('Image exceeds pixel limit')
        return ImageOps.exif_transpose(image).convert('RGB')
