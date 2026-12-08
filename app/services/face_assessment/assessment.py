from dataclasses import asdict
from threading import Lock

import numpy as np

from app.services.face_positioning.positioning import assess_position, positioning_metrics
from app.services.quality_assessment.assessor import assess_quality
from app.services.head_pose.estimator import estimate_pose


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


class FaceAssessmentService:
    def __init__(self, detector, landmarker):
        self.detector = detector
        self.landmarker = landmarker
        self.lock = Lock()

    def close(self):
        with self.lock:
            try:
                self.detector.close()
            finally:
                self.landmarker.close()

    def analyze(self, image):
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
            position = assess_position(face.box, image.width, image.height)
            result['positioning'] = {'suitable': position == 'OK', 'reason_code': position,
                                     **positioning_metrics(face.box, image.width, image.height)}
            if position != 'OK':
                return fail(position)
            result['quality'] = assess_quality(image, face.box)
            if not result['quality']['suitable']:
                flags = result['quality']['flags']
                return fail(next(code for code in ('LOW_LIGHT', 'OVEREXPOSED', 'EXCESSIVE_BACKLIGHT', 'IMAGE_BLURRY', 'FACE_TOO_SMALL') if code in flags))
            landmarks = self.landmarker.extract(rgb)
            if len(landmarks.face_landmarks) != 1:
                return fail('LANDMARKS_UNAVAILABLE')
            points = landmarks.face_landmarks[0]
            result['landmarks'] = {'count': len(points), 'points': [dict(x=float(p.x), y=float(p.y), z=float(p.z)) for p in points],
                                   'blendshapes': {c.category_name: float(c.score) for c in landmarks.face_blendshapes[0]} if landmarks.face_blendshapes else {}}
            if len(landmarks.facial_transformation_matrixes) != 1:
                return fail('POSE_UNAVAILABLE')
            try:
                result['head_pose'] = estimate_pose(landmarks.facial_transformation_matrixes[0])
            except ValueError:
                return fail('POSE_UNAVAILABLE')
        result.update(status='OK', reason_code='OK', instruction='Frame assessment complete.')
        return result
