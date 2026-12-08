import numpy as np
import pytest

from liveness_service.core.image import (
    convert_bgr_to_rgb,
    convert_to_grayscale,
    get_image_dimensions,
    load_image,
    validate_image,
)


def test_valid_image():
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    validate_image(image)


def test_invalid_image():
    with pytest.raises(ValueError):
        validate_image(None)


def test_empty_image():
    image = np.array([], dtype=np.uint8)

    with pytest.raises(ValueError):
        validate_image(image)


def test_bgr_to_rgb():
    image = np.array(
        [[[0, 0, 255]]],
        dtype=np.uint8
    )

    result = convert_bgr_to_rgb(image)

    assert result.tolist() == [[[255, 0, 0]]]


def test_grayscale_conversion():
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    result = convert_to_grayscale(image)

    assert result.shape == (480, 640)


def test_image_dimensions():
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    result = get_image_dimensions(image)

    assert result == {
        "width": 640,
        "height": 480,
        "channels": 3,
    }


def test_missing_image():
    with pytest.raises(FileNotFoundError):
        load_image("nonexistent_image.jpg")