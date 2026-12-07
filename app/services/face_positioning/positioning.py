import math


def assess_position(box, width, height, min_ratio=0.30, max_ratio=0.65, center_tolerance=0.10):
    x, y, w, h = box.x, box.y, box.width, box.height
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return 'INVALID_FACE_BOX'
    if x < 0 or y < 0 or x + w > width or y + h > height:
        return 'FACE_OUT_OF_FRAME'
    if w / width < min_ratio:
        return 'FACE_TOO_FAR'
    if w / width > max_ratio:
        return 'FACE_TOO_CLOSE'
    if abs((x + w / 2) / width - .5) > center_tolerance or abs((y + h / 2) / height - .5) > center_tolerance:
        return 'FACE_NOT_CENTERED'
    return 'OK'
