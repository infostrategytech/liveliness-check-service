"""Run against real model files when they are installed (liveness models fetch). Skipped otherwise."""
import io

import numpy as np
from PIL import Image

from liveness_service.core.types import FaceBox
from tests.conftest import requires_models


def _sample(seed=1) -> bytes:
    rng = np.random.default_rng(seed)
    arr = np.full((320, 320, 3), 135, dtype=np.uint8)
    yy, xx = np.ogrid[:320, :320]
    arr[((xx - 160) / 70.0) ** 2 + ((yy - 160) / 85.0) ** 2 <= 1.0] = [165, 125, 95]
    arr = np.clip(arr.astype(np.int16) + rng.integers(-5, 6, size=arr.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=90)
    return buf.getvalue()


@requires_models("face_embedder")
def test_embedder_unit_vectors_and_batch_consistency(real_container):
    emb = real_container.face_embedder
    rng = np.random.default_rng(0)
    faces = [rng.integers(0, 255, (112, 112, 3), dtype=np.uint8) for _ in range(2)]
    single = [emb.embed(f) for f in faces]
    for s, b in zip(single, emb.embed_many(faces), strict=True):
        assert np.isclose(np.linalg.norm(s), 1.0, atol=1e-5) and np.allclose(s, b, atol=1e-4)


@requires_models("pad_minifasnet_v2", "pad_minifasnet_v1se")
def test_pad_ensemble_bands(real_container):
    pad = real_container.pad_model
    res = pad.evaluate_frame(_sample(7), face_box=FaceBox(85, 70, 150, 180))
    assert res["band"] in ("GENUINE", "INCONCLUSIVE", "SUSPECTED_SPOOF")
    assert abs(res["live_score"] + res["spoof_score"] - 1.0) < 1e-3
    assert set(res["per_model"]) == {"minifasnet_v2", "minifasnet_v1se"}


@requires_models("occlusion_classifier")
def test_occlusion_gate_typed_response(real_container):
    res = real_container.occlusion_gate.analyze_frame(_sample(3), face_box=FaceBox(85, 70, 150, 180))
    assert res["status"] in ("OK", "RECAPTURE") and res["reason_code"]
    assert set(res["probabilities"]) == {"glasses", "covered_lower_face", "other_occlusion"}


@requires_models("face_detector", "face_landmarker")
def test_frame_assessor_runs(real_container):
    res = real_container.frame_assessor.analyze(Image.open(io.BytesIO(_sample(2))).convert("RGB"))
    assert res["status"] in ("OK", "RECAPTURE")
