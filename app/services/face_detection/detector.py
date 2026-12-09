from dataclasses import dataclass

from app.schemas.liveness import FaceBox


@dataclass
class DetectedFace:
    box: FaceBox
    confidence: float


class FaceDetectionService:
    def __init__(self, model_path, confidence=0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        self.mp = mp
        self.model = vision.FaceDetector.create_from_options(
            vision.FaceDetectorOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                min_detection_confidence=confidence,
            )
        )

    def detect(self, rgb):
        import numpy as np
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=np.ascontiguousarray(rgb))
        faces = [DetectedFace(FaceBox(d.bounding_box.origin_x, d.bounding_box.origin_y,
                                     d.bounding_box.width, d.bounding_box.height),
                             float(d.categories[0].score))
                for d in self.model.detect(image).detections]
        return sorted(faces, key=lambda face: face.confidence, reverse=True)

    def close(self):
        self.model.close()
