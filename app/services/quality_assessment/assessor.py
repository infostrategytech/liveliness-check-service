from PIL import Image
from dataclasses import asdict

from app.services.quality_assessment.metrics import assess_frame_quality
from app.utils.face_crop import crop_face_square_padded, IMG_SIZE


def assess_quality(image, box):
    crop = crop_face_square_padded(image, box).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    return asdict(assess_frame_quality(image, crop, box))
