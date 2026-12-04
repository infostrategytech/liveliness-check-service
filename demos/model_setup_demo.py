"""Verify model initialization without a webcam or customer images."""
from time import perf_counter

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from app.core.config import settings


def verify_face_detector():
    options = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(settings.FACE_DETECTOR_MODEL_PATH)
        ),
        min_detection_confidence=settings.MIN_FACE_DETECTION_CONFIDENCE,
    )
    start = perf_counter()
    with vision.FaceDetector.create_from_options(options):
        print(f"Face detector loaded: {(perf_counter() - start)*1000:.2f} ms")


def verify_face_landmarker():
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(settings.FACE_LANDMARKER_MODEL_PATH)
        ),
        min_face_detection_confidence=settings.MIN_FACE_DETECTION_CONFIDENCE,
        min_face_presence_confidence=settings.MIN_FACE_PRESENCE_CONFIDENCE,
        min_tracking_confidence=settings.MIN_FACE_TRACKING_CONFIDENCE,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=True,
    )
    start = perf_counter()
    with vision.FaceLandmarker.create_from_options(options):
        print(f"Face landmarker loaded: {(perf_counter() - start)*1000:.2f} ms")


def main():
    for path in (settings.FACE_DETECTOR_MODEL_PATH, settings.FACE_LANDMARKER_MODEL_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Missing model: {path}. Run bash scripts/download_models.sh")
    verify_face_detector()
    verify_face_landmarker()
    print("All models initialized successfully.")


if __name__ == "__main__":
    main()
