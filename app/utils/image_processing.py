from pathlib import Path

import cv2
import numpy as np


def validate_image(image: np.ndarray) -> None:
    """Validate an 8-bit BGR image."""

    if image is None:
        raise ValueError("Image cannot be None.")

    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")

    if image.size == 0:
        raise ValueError("Image cannot be empty.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "Image must have three colour channels."
        )

    if image.dtype != np.uint8:
        raise ValueError("Image must have uint8 data type.")


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from a local file."""

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
    )

    validate_image(image)

    return image


def convert_bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to RGB."""

    validate_image(image)

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to grayscale."""

    validate_image(image)

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def get_image_dimensions(image: np.ndarray) -> dict:
    """Return image dimensions."""

    validate_image(image)

    height, width, channels = image.shape

    return {
        "width": width,
        "height": height,
        "channels": channels,
    }