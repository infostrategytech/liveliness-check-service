
import io
import numpy as np
from PIL import Image

from app.core.config import settings
from app.schemas.liveness import FaceBox
from app.services.face_assessment.occlusion import OcclusionONNXService
from app.services.quality_assessment.metrics import assess_frame_quality
from app.utils.face_crop import crop_face_square_padded, resize_and_to_nchw
from app.utils.image_processing import load_rgb_image


def _make_jpeg(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_edge_padded_crop_preserves_square_aspect():
    img = Image.fromarray(np.full((480, 640, 3), 128, dtype=np.uint8))
    crop = crop_face_square_padded(img, box=FaceBox(x=5, y=100, width=200, height=200))
    assert crop.width == crop.height
    crop_112, tensor = resize_and_to_nchw(crop)
    assert crop_112.size == (112, 112)
    assert tensor.shape == (1, 3, 112, 112)
    assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0


def test_quality_flags_low_light_and_backlight():
    box = FaceBox(x=200, y=120, width=200, height=200)
    dark = Image.fromarray(np.full((480, 640, 3), 20, dtype=np.uint8))
    q_dark = assess_frame_quality(dark, dark.resize((112, 112)), box=box)
    assert "LOW_LIGHT" in q_dark.flags
    assert not q_dark.suitable

    backlit = np.full((480, 640, 3), 235, dtype=np.uint8)
    backlit[120:320, 200:400] = 70
    im_bl = Image.fromarray(backlit)
    q_bl = assess_frame_quality(im_bl, crop_face_square_padded(im_bl, box).resize((112, 112)), box=box)
    assert "EXCESSIVE_BACKLIGHT" in q_bl.flags


def test_onnx_service_returns_typed_response():
    if not settings.OCCLUSION_FP32_MODEL_PATH.is_file():
        return
    svc = OcclusionONNXService(settings.OCCLUSION_FP32_MODEL_PATH, settings.OCCLUSION_THRESHOLDS_PATH)
    arr = np.full((480, 640, 3), 140, dtype=np.uint8)
    arr[::4, ::4] = 210
    res = svc.analyze_frame(_make_jpeg(arr), face_box=FaceBox(x=200, y=120, width=200, height=200))
    assert res["status"] in ("OK", "RECAPTURE")
    assert res["reason_code"] is not None
    assert res["threshold"] == 0.5
    assert set(res["probabilities"].keys()) == {"glasses", "covered_lower_face", "other_occlusion"}
    assert load_rgb_image(arr).size == (640, 480)
