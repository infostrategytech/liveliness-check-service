import numpy as np
import pytest

from liveness_service.pipelines.face_match.alignment import ARCFACE_TEMPLATE, align_face, estimate_similarity
from liveness_service.pipelines.face_match.decision import decide
from liveness_service.pipelines.face_match.pipeline import FaceMatchPipeline
from liveness_service.pipelines.face_match.quality import ID_PHOTO_POLICY, SELFIE_POLICY, assess, is_grayscale
from liveness_service.pipelines.face_match.types import MatchReason, QualityIssue
from tests.fakes import LENIENT, FakeEmbedder, FakeLocator, face_at, jpeg, pair_with_score


def service(locator=None, embedder=None, margin=0.05):
    return FaceMatchPipeline(locator or FakeLocator(), embedder or FakeEmbedder(), inconclusive_margin=margin,
                            selfie_policy=LENIENT, id_policy=LENIENT)


def test_similarity_transform_recovers_known_mapping():
    angle, scale, shift = np.radians(12), 2.3, np.array([40.0, -15.0])
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    src = (ARCFACE_TEMPLATE @ rot.T) * scale + shift
    m = estimate_similarity(src, ARCFACE_TEMPLATE)
    mapped = src @ m[:, :2].T + m[:, 2]
    assert np.allclose(mapped, ARCFACE_TEMPLATE, atol=1e-6)


def test_align_face_output_shape():
    rgb = np.zeros((300, 300, 3), np.uint8)
    assert align_face(rgb, face_at().five_points).shape == (112, 112, 3)


@pytest.mark.parametrize("score,reason", [
    (0.50, MatchReason.MATCH_ABOVE_THRESHOLD),
    (0.42, MatchReason.MATCH_ABOVE_THRESHOLD),
    (0.39, MatchReason.MATCH_INCONCLUSIVE),
    (0.30, MatchReason.SCORE_BELOW_THRESHOLD),
])
def test_decision_bands(score, reason):
    assert decide(score, threshold=0.42, inconclusive_margin=0.05) is reason


@pytest.mark.parametrize("score,reason", [(0.8, "MATCH_ABOVE_THRESHOLD"), (0.1, "SCORE_BELOW_THRESHOLD")])
def test_compare_scores_and_decides(score, reason):
    svc = service(embedder=FakeEmbedder(pair_with_score(score)))
    res = svc.compare(jpeg(1), jpeg(2), threshold=0.42)
    assert res.status == "COMPLETED"
    assert res.reason_code.value == reason
    assert res.similarity_score == pytest.approx(score, abs=1e-4)
    assert res.threshold_applied == 0.42
    assert res.model_version == "fake_embedder_v0"


def test_missing_id_photo():
    res = service().compare(jpeg(1), None, threshold=0.4)
    assert res.reason_code is MatchReason.ID_PHOTO_UNAVAILABLE and res.similarity_score is None


def test_no_face_in_id_photo_is_unsuitable_not_scored():
    svc = service(locator=FakeLocator([[face_at()], []]), embedder=FakeEmbedder(pair_with_score(0.9)))
    res = svc.compare(jpeg(1), jpeg(2), threshold=0.4)
    assert res.reason_code is MatchReason.IMAGE_UNSUITABLE
    assert res.id_photo_quality.issue is QualityIssue.NO_FACE
    assert res.detail == "id_photo" and res.similarity_score is None


def test_two_faces_in_selfie_rejected():
    svc = service(locator=FakeLocator([[face_at(), face_at(offset=(10, 10))], [face_at()]]))
    assert svc.compare(jpeg(1), jpeg(2), 0.4).selfie_quality.issue is QualityIssue.MULTIPLE_FACES


def test_undecodable_image():
    res = service().compare(b"not an image", jpeg(2), 0.4)
    assert res.selfie_quality.issue is QualityIssue.DECODE_FAILED


def test_model_failure_is_typed_tech_error():
    res = service(embedder=FakeEmbedder(error=RuntimeError("onnx crash"))).compare(jpeg(1), jpeg(2), 0.4)
    assert res.status == "ERROR" and res.reason_code is MatchReason.COMPARISON_TECH_ERROR


def test_small_id_photo_is_upscaled_and_points_mapped_back():
    seen = []

    class Recorder(FakeLocator):
        def locate(self, rgb):
            seen.append(rgb.shape[:2])
            return [face_at(scale=rgb.shape[0] / 300)]

    svc = service(locator=Recorder(), embedder=FakeEmbedder(pair_with_score(0.9)))
    res = svc.compare(jpeg(1, size=320), jpeg(2, size=120), 0.4)
    assert seen[1] == (256, 256)
    assert res.id_photo_quality.metrics["inter_eye_px"] < 40  # measured in original pixels


def test_quality_flags():
    face = face_at(scale=0.3)  # inter-eye ~ 10 px
    dark = np.full((112, 112, 3), 10, np.uint8)
    q = assess(face, dark, dark, SELFIE_POLICY)
    assert q.issue is QualityIssue.FACE_TOO_SMALL
    assert "GRAYSCALE" in q.notes and is_grayscale(dark)
    q2 = assess(face_at(scale=3), dark, dark, ID_PHOTO_POLICY)
    assert q2.issue is QualityIssue.LOW_LIGHT
