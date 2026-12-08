from dataclasses import asdict

from PIL import Image

from liveness_service.core.face_crop import IMG_SIZE, crop_face_square_padded
from liveness_service.core.types import QualityConfig
from liveness_service.pipelines.quality.metrics import assess_frame_quality


def assess_quality(image, box, cfg: QualityConfig = QualityConfig()):
    crop = crop_face_square_padded(image, box).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    return asdict(assess_frame_quality(image, crop, box, cfg))
