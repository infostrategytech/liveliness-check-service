"""Quality-gate calibration: thresholds from labelled data, group fairness report, loading and the CLI."""
import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from liveness_service.core.types import FaceBox, QualityConfig
from liveness_service.evaluation.calibration import calibrate_quality, read_labels, write_thresholds
from liveness_service.pipelines.quality.config import load_quality_config

rng = np.random.default_rng(1)


def rec(label, group="A", sharp=120.0, bright=140.0, backlight=0.0):
    return {"label": label, "group": group, "metrics": {
        "face_min_side_px": 200, "sharpness": sharp, "face_brightness": bright,
        "bg_brightness": bright + backlight, "backlight_diff": backlight}}


def dataset(dark_group_shift=0.0, b_count=400):
    good = [rec("good", "A", rng.normal(120, 25), rng.normal(140, 20), rng.normal(0, 15)) for _ in range(400)]
    good += [rec("good", "B", rng.normal(120, 25), rng.normal(95 + dark_group_shift, 15), rng.normal(0, 15))
             for _ in range(b_count)]
    bad = ([rec("blurry", sharp=rng.uniform(2, 30)) for _ in range(60)]
           + [rec("dark", bright=rng.uniform(5, 35)) for _ in range(60)]
           + [rec("overexposed", bright=rng.uniform(240, 255)) for _ in range(60)]
           + [rec("backlit", bright=80, backlight=rng.uniform(100, 160)) for _ in range(60)])
    return good + bad


def test_thresholds_hold_the_good_frame_budget_and_catch_defects():
    report = calibrate_quality(dataset(), target_frr=0.02)
    assert report.groups[0]["group"] == "ALL" and report.groups[0]["frr"] <= 0.03
    by_rule = {r["rule"]: r for r in report.rules}
    assert all(r["defect_caught"] >= 0.9 for r in by_rule.values())
    assert by_rule["min_face_brightness"]["threshold"] < 80 and by_rule["max_face_brightness"]["threshold"] > 160
    assert not [w for w in report.warnings if "Only" in w]


def test_group_rejected_far_more_than_others_is_flagged():
    # Group B is small and its good frames sit much darker: the shared brightness floor lands in B's tail, so B
    # carries most of the false rejects. The report must surface that.
    report = calibrate_quality(dataset(dark_group_shift=-40, b_count=40), target_frr=0.02)
    flagged = {g["group"] for g in report.groups if g["flagged"]}
    assert "B" in flagged and any("Group 'B'" in w for w in report.warnings)


def test_small_dataset_warns_and_no_good_frames_refused():
    report = calibrate_quality([rec("good") for _ in range(20)])
    assert any("Only 20 good frames" in w for w in report.warnings)
    with pytest.raises(ValueError):
        calibrate_quality([rec("dark")])


def test_thresholds_file_round_trip(tmp_path):
    report = calibrate_quality(dataset())
    path = tmp_path / "quality_thresholds.yaml"
    write_thresholds(report, path)
    cfg = load_quality_config(path)
    assert cfg.min_sharpness == report.thresholds["min_sharpness"]
    assert load_quality_config(tmp_path / "missing.yaml") == QualityConfig()
    path.write_text("min_sharpnes: 10\n")
    with pytest.raises(ValueError, match="unknown"):
        load_quality_config(path)


def test_settings_and_client_config_use_calibrated_thresholds(tmp_path, make_client, test_settings):
    path = tmp_path / "q.yaml"
    path.write_text("min_sharpness: 33.0\n")
    test_settings.QUALITY_THRESHOLDS_PATH = path
    assert test_settings.quality.min_sharpness == 33.0
    client, _ = make_client()
    assert client.get("/config.json").json()["quality"]["min_sharpness"] == 33.0


def test_recorder_logs_quality_metrics():
    from liveness_service.monitoring.recorder import DecisionRecorder

    log = SimpleNamespace(records=[])
    log.log = log.records.append
    q = {"face_min_side_px": 210.0, "sharpness": 88.1, "face_brightness": 130.0, "bg_brightness": 120.0,
         "backlight_diff": -10.0, "flags": [], "suitable": True}
    DecisionRecorder(log).liveness("passive", {"status": "STEP_UP_REQUIRED", "reason_code": "X",
                                               "occlusion": {"quality": q}}, {})
    assert log.records[0]["quality"]["sharpness"] == 88.1 and "suitable" not in log.records[0]["quality"]


def test_cli_calibrate_end_to_end(tmp_path, monkeypatch, capsys):
    from liveness_service import cli
    from liveness_service.api import container as container_mod

    (tmp_path / "img").mkdir()
    rows = ["file,label,group"]
    for i in range(30):
        Image.fromarray(rng.integers(60, 200, (240, 320, 3), dtype=np.uint8)).save(tmp_path / f"img/g{i}.jpg")
        rows.append(f"g{i}.jpg,good,A")
    Image.fromarray(np.full((240, 320, 3), 10, np.uint8)).save(tmp_path / "img/d.jpg")
    rows.append("d.jpg,dark,A")
    (tmp_path / "labels.csv").write_text("\n".join(rows))
    detector = SimpleNamespace(detect=lambda rgb: [SimpleNamespace(box=FaceBox(80, 40, 160, 160))])
    monkeypatch.setattr(container_mod.ServiceContainer, "face_detector", property(lambda self: detector))
    out = tmp_path / "configs" / "q.yaml"
    monkeypatch.setenv("QUALITY_THRESHOLDS_PATH", str(out))
    cli.get_settings.cache_clear() if hasattr(cli.get_settings, "cache_clear") else None
    rc = cli.main(["calibrate", "quality", "--data", str(tmp_path / "img"), "--labels", str(tmp_path / "labels.csv"),
                   "--report", str(tmp_path / "r.json"), "--write"])
    text = capsys.readouterr().out
    assert rc == 0 and "min_sharpness" in text and "Only 30 good frames" in text
    assert json.loads((tmp_path / "r.json").read_text())["counts"] == {"dark": 1, "good": 30}
    assert out.is_file() and load_quality_config(out) != QualityConfig()
    assert len(read_labels(tmp_path / "labels.csv")) == 31
    assert asdict(load_quality_config(out)).keys() == asdict(QualityConfig()).keys()
