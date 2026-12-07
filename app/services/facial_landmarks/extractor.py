class FacialLandmarkService:
    def __init__(self, model_path, detection_confidence=0.5, presence_confidence=0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        self.mp = mp
        self.model = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=2,
                min_face_detection_confidence=detection_confidence,
                min_face_presence_confidence=presence_confidence,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )

    def extract(self, rgb):
        import numpy as np
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=np.ascontiguousarray(rgb))
        return self.model.detect(image)

    def close(self):
        self.model.close()
