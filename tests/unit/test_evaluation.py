import numpy as np
import pytest

from liveness_service.evaluation import ReleaseGate
from liveness_service.evaluation import metrics as M

GATES = {
    "face_match": {"min_impostor_pairs": 3000, "max_fnmr_at_target_fmr": 0.05, "max_failure_to_acquire": 0.03,
                   "max_slice_fnmr_gap": 0.05},
    "pad": {"max_bpcer_at_target_apcer": 0.10},
}


def test_threshold_for_fmr_respects_target():
    impostor = np.linspace(0, 1, 1000)
    t = M.threshold_for_fmr(impostor, 0.01)
    assert np.mean(impostor >= t) <= 0.01
    assert M.fnmr_at_fmr(np.full(100, 0.995), impostor, 0.01).fnmr == 0.0


def test_apcer_uses_worst_species():
    res = M.apcer_bpcer(np.array([0.9, 0.95, 0.6]), {"print": [0.1, 0.2], "replay": [0.8, 0.1]}, threshold=0.75)
    assert res["apcer_max"] == 0.5 and res["bpcer"] == pytest.approx(1 / 3)


def test_slice_gap_ignores_small_slices():
    recs = [{"score": 0.9, "label": 1, "tone": "a"}] * 40 + [{"score": 0.1, "label": 1, "tone": "b"}] * 40 \
        + [{"score": 0.1, "label": 1, "tone": "c"}] * 3
    slices = M.slice_rates(recs, "tone", 0.5)
    assert M.max_gap(slices, "fnmr", min_n=30) == 1.0
    assert slices["c"]["n_genuine"] == 3


def test_face_match_gate_flags_small_dataset():
    rep = {"task": "face_match", "counts": {"impostor": 100}, "at_target_fmr": {"fnmr": 0.01},
           "failure_to_acquire": {"rate": 0.0}, "slice_fnmr_gap": 0.0}
    result = ReleaseGate(GATES).check(rep)
    assert not result.passed and len(result.failures) == 1


def test_pad_gate():
    assert ReleaseGate(GATES).check({"task": "pad", "at_target_apcer": {"bpcer": 0.05}}).passed
    assert not ReleaseGate(GATES).check({"task": "pad", "at_target_apcer": {"bpcer": 0.2}}).passed
