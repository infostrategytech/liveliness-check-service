import json

import numpy as np

from liveness_service.monitoring import DecisionRecorder, PredictionLogger
from liveness_service.monitoring.drift import DriftMonitor, psi


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0.6, 0.1, 5000)
    assert psi(ref, rng.normal(0.6, 0.1, 2000)) < 0.1
    assert psi(ref, rng.normal(0.4, 0.1, 2000)) > 0.25


def test_drift_monitor_reads_prediction_log(tmp_path):
    log = tmp_path / "p.jsonl"
    rng = np.random.default_rng(1)
    now = 1_000_000_000.0
    rows = [{"ts": now - 20 * 86400, "task": "face_match", "score": float(s), "reason_code": "X"}
            for s in rng.normal(0.6, 0.1, 500)]
    rows += [{"ts": now - 86400, "task": "face_match", "score": float(s), "reason_code": "Y"}
             for s in rng.normal(0.3, 0.1, 300)]
    log.write_text("\n".join(json.dumps(r) for r in rows))
    rep = DriftMonitor(log).report("face_match", reference_days=28, current_days=7, now=now)
    assert rep.level == "alert" and rep.current["n"] == 300


def test_recorder_logs_liveness(tmp_path):
    path = tmp_path / "p.jsonl"
    DecisionRecorder(PredictionLogger(path)).liveness(
        "passive", {"status": "SUCCESSFUL", "reason_code": "PASSIVE_LIVE_VERIFIED",
                    "passive_pad": {"live_score": 0.9, "band": "GENUINE", "model_version": "v"}}, {})
    rec = json.loads(path.read_text())
    assert rec["task"] == "liveness" and rec["pad_live_score"] == 0.9
