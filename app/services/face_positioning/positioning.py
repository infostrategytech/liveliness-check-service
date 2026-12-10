import math

MIN_RATIO = 0.25
MAX_RATIO = 0.75
CENTER_TOLERANCE = 0.15
MIN_FACE_PX = 150
EDGE_MARGIN = 0.02


def assess_position(box, width, height, min_ratio=MIN_RATIO,
                    max_ratio=MAX_RATIO, center_tolerance=CENTER_TOLERANCE,
                    min_face_px=MIN_FACE_PX, edge_margin=EDGE_MARGIN):
    x, y, w, h = box.x, box.y, box.width, box.height
    if not all(math.isfinite(v) for v in (x, y, w, h, width, height)) or min(w, h, width, height) <= 0:
        return 'INVALID_FACE_BOX'
    mx, my = width * edge_margin, height * edge_margin
    if x < mx or y < my or x + w > width - mx or y + h > height - my:
        return 'FACE_OUT_OF_FRAME'
    ratio = w / min(width, height)
    if min(w, h) < min_face_px or ratio < min_ratio:
        return 'FACE_TOO_FAR'
    if ratio > max_ratio:
        return 'FACE_TOO_CLOSE'
    if abs((x + w / 2) / width - .5) > center_tolerance or abs((y + h / 2) / height - .5) > center_tolerance:
        return 'FACE_NOT_CENTERED'
    return 'OK'


def positioning_metrics(box, width, height):
    return {
        'face_ratio': box.width / min(width, height),
        'center_x': (box.x + box.width / 2) / width,
        'center_y': (box.y + box.height / 2) / height,
        'face_min_side_px': min(box.width, box.height),
        'thresholds': {'min_ratio': MIN_RATIO, 'max_ratio': MAX_RATIO,
                       'center_tolerance': CENTER_TOLERANCE,
                       'min_face_px': MIN_FACE_PX, 'edge_margin': EDGE_MARGIN},
    }
