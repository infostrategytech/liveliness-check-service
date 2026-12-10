from dataclasses import asdict, replace
from threading import Lock

import numpy as np

from liveness_service.core.types import QualityConfig
from liveness_service.pipelines.frame_assessment.head_pose import estimate_pose, estimate_pose_from_landmarks
from liveness_service.pipelines.frame_assessment.positioning import (
    DEFAULT_POSITIONING,
    PositioningConfig,
    assess_position,
    positioning_metrics,
)
from liveness_service.pipelines.quality.assessor import assess_quality

HEAD_TURN_CENTER_TOLERANCE = 0.22

INSTRUCTIONS = {
    'NO_FACE': 'Position your face in the camera.',
    'MULTIPLE_FACES': 'Only one person should be in the frame.',
    'FACE_TOO_FAR': 'Move closer to the camera.',
    'FACE_TOO_CLOSE': 'Move farther from the camera.',
    'FACE_NOT_CENTERED': 'Center your face in the frame.',
    'FACE_OUT_OF_FRAME': 'Keep your entire face in the frame.',
    'INVALID_FACE_BOX': 'Reposition your face and retry.',
    'LOW_LIGHT': 'Move to a better-lit area.',
    'OVEREXPOSED': 'Reduce direct light on your face.',
    'EXCESSIVE_BACKLIGHT': 'Avoid bright light behind you.',
    'IMAGE_BLURRY': 'Hold still and clean the camera lens.',
    'FACE_TOO_SMALL': 'Move closer to the camera.',
    'LANDMARKS_UNAVAILABLE': 'Keep your face visible and retry.',
    'POSE_UNAVAILABLE': 'Reposition your face and retry.',
}


class FrameAssessor:
    """Server-side frame checks: one face, positioning, image quality, landmarks and head pose."""

    def __init__(self, detector, landmarker, positioning: PositioningConfig = DEFAULT_POSITIONING,
                 quality: QualityConfig = QualityConfig()):
        self.detector = detector
        self.landmarker = landmarker
        self.positioning = positioning
        self.head_turn_positioning = replace(positioning, center_tolerance=HEAD_TURN_CENTER_TOLERANCE)
        self.quality = quality
        self.lock = Lock()

    @property
    def model_version(self) -> str:
        return f"{getattr(self.detector, 'version', '?')}+{getattr(self.landmarker, 'version', '?')}"

    def close(self):
        with self.lock:
            try:
                self.detector.close()
            finally:
                self.landmarker.close()

    def analyze(self, image, *, head_turn: bool = False):
        rgb = np.asarray(image, dtype=np.uint8)
        result = {'status': 'RECAPTURE', 'reason_code': None, 'instruction': None,
                  'image': {'width': image.width, 'height': image.height},
                  'face_count': None, 'face': None, 'positioning': None,
                  'quality': None, 'landmarks': None, 'head_pose': None}

        def fail(code):
            result.update(reason_code=code, instruction=INSTRUCTIONS[code])
            return result

        with self.lock:
            faces = self.detector.detect(rgb)
            result['face_count'] = len(faces)
            if not faces:
                return fail('NO_FACE')
            if len(faces) != 1:
                return fail('MULTIPLE_FACES')
            face = faces[0]
            result['face'] = asdict(face)
            config = self.head_turn_positioning if head_turn else self.positioning
            position = assess_position(face.box, image.width, image.height, config)
            result['positioning'] = {'suitable': position == 'OK', 'reason_code': position,
                                     **positioning_metrics(face.box, image.width, image.height, config)}
            if position != 'OK':
                return fail(position)
            result['quality'] = assess_quality(image, face.box, self.quality)
            if not result['quality']['suitable']:
                flags = result['quality']['flags']
                return fail(next(code for code in ('LOW_LIGHT', 'OVEREXPOSED', 'EXCESSIVE_BACKLIGHT', 'IMAGE_BLURRY', 'FACE_TOO_SMALL') if code in flags))
            landmarks = self.landmarker.extract(rgb)
            if len(landmarks.face_landmarks) != 1:
                return fail('LANDMARKS_UNAVAILABLE')
            points = landmarks.face_landmarks[0]
            result['landmarks'] = {'count': len(points), 'points': [dict(x=float(p.x), y=float(p.y), z=float(p.z)) for p in points],
                                   'blendshapes': {c.category_name: float(c.score) for c in landmarks.face_blendshapes[0]} if landmarks.face_blendshapes else {}}
            pose = None
            try:
                pose = estimate_pose_from_landmarks(points, image.width, image.height)
            except ValueError:
                if len(landmarks.facial_transformation_matrixes) == 1:
                    try:
                        pose = estimate_pose(landmarks.facial_transformation_matrixes[0])
                    except ValueError:
                        pose = None
            if pose is None:
                return fail('POSE_UNAVAILABLE')
            result['head_pose'] = pose
        result.update(status='OK', reason_code='OK', instruction='Frame assessment complete.')
        return result
