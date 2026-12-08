"""Model wrappers. One class per model, all built from the model registry."""
from liveness_service.inference.base import InferenceModel, MediaPipeModel, OnnxModel
from liveness_service.inference.face_detector import DetectedFace, FaceDetector
from liveness_service.inference.face_embedder import EmbedderPreprocess, FaceEmbedder, OnnxFaceEmbedder
from liveness_service.inference.face_landmarker import FaceLandmarker
from liveness_service.inference.occlusion_classifier import OcclusionClassifier, OcclusionPrediction
from liveness_service.inference.pad_model import MiniFASNet, PassivePADModel

__all__ = [
    "InferenceModel", "OnnxModel", "MediaPipeModel", "FaceDetector", "DetectedFace", "FaceLandmarker",
    "OcclusionClassifier", "OcclusionPrediction", "MiniFASNet", "PassivePADModel", "FaceEmbedder",
    "EmbedderPreprocess", "OnnxFaceEmbedder",
]
