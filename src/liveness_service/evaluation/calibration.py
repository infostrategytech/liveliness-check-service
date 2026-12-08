"""Data-driven thresholds for the image quality gate.

Input: labelled capture records. Each record has a label ("good" for frames a reviewer accepts, or the defect the
frame has: "blurry", "dark", "overexposed", "backlit"), an optional group (for example a skin-tone band or a
device class) and the measured quality metrics.

For each rule the threshold is set from the good frames only, so that at most `target_frr` of good frames fail it.
The report then shows how many of the matching defective frames the new threshold catches, and the false-reject
rate per group so a threshold that rejects one group far more than the rest is visible before it ships.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import yaml

from liveness_service.core.types import QualityConfig
from liveness_service.pipelines.quality.config import load_quality_config  # noqa: F401  (re-export)
from liveness_service.pipelines.quality.metrics import quality_flags

GOOD = "good"


@dataclass(frozen=True)
class Rule:
    key: str          # QualityConfig field
    metric: str       # metric the rule reads
    side: str         # "min": fail below the threshold; "max": fail above it
    defect: str       # label of the frames the rule is meant to catch


RULES = (
    Rule("min_sharpness", "sharpness", "min", "blurry"),
    Rule("min_face_brightness", "face_brightness", "min", "dark"),
    Rule("max_face_brightness", "face_brightness", "max", "overexposed"),
    Rule("max_backlight_diff", "backlight_diff", "max", "backlit"),
)
METRICS = ("face_min_side_px", "sharpness", "face_brightness", "bg_brightness", "backlight_diff")


@dataclass
class CalibrationReport:
    target_frr: float
    thresholds: Dict[str, float]
    previous: Dict[str, float]
    rules: List[Dict[str, Any]] = field(default_factory=list)
    groups: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _flags(rec: Dict[str, Any], cfg: QualityConfig) -> List[str]:
    m = rec["metrics"]
    return quality_flags(m["face_min_side_px"], m["sharpness"], m["face_brightness"], m["bg_brightness"], cfg)


def calibrate_quality(records: Iterable[Dict[str, Any]], target_frr: float = 0.02,
                      base: QualityConfig = QualityConfig(), min_good: int = 200, min_defect: int = 30,
                      max_group_frr_ratio: float = 1.5) -> CalibrationReport:
    recs = [r for r in records if r.get("metrics")]
    by_label: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_label[r["label"]].append(r)
    good = by_label.get(GOOD, [])
    if not good:
        raise ValueError("No 'good' records: thresholds are set from accepted frames, so at least some are needed")

    report = CalibrationReport(target_frr, {}, asdict(base), counts={k: len(v) for k, v in sorted(by_label.items())})
    if len(good) < min_good:
        report.warnings.append(f"Only {len(good)} good frames; aim for at least {min_good} before trusting this.")

    # Split the false-reject budget across the rules so the combined rate stays near the target.
    per_rule = target_frr / len(RULES)
    values: Dict[str, float] = {}
    for rule in RULES:
        g = np.array([r["metrics"][rule.metric] for r in good], dtype=float)
        thr = float(np.quantile(g, per_rule if rule.side == "min" else 1 - per_rule))
        values[rule.key] = round(thr, 2)
        bad = np.array([r["metrics"][rule.metric] for r in by_label.get(rule.defect, [])], dtype=float)
        caught = (bad < thr) if rule.side == "min" else (bad > thr)
        good_fail = (g < thr) if rule.side == "min" else (g > thr)
        entry = {"rule": rule.key, "metric": rule.metric, "threshold": values[rule.key],
                 "previous": getattr(base, rule.key), "good_frr": round(float(good_fail.mean()), 4),
                 "defect_label": rule.defect, "defect_n": int(bad.size),
                 "defect_caught": round(float(caught.mean()), 4) if bad.size else None}
        report.rules.append(entry)
        if bad.size < min_defect:
            report.warnings.append(f"'{rule.defect}': {bad.size} examples; detection rate for {rule.key} is unreliable.")

    cfg = QualityConfig(**{**asdict(base), **values})
    report.thresholds = {f.name: getattr(cfg, f.name) for f in fields(QualityConfig)}

    overall = np.mean([bool(_flags(r, cfg)) for r in good])
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in good:
        grouped[str(r.get("group") or "unspecified")].append(r)
    for name, rs in sorted(grouped.items()):
        frr = float(np.mean([bool(_flags(r, cfg)) for r in rs]))
        flagged = bool(frr > max(target_frr, overall * max_group_frr_ratio))
        report.groups.append({"group": name, "good_n": len(rs), "frr": round(frr, 4), "flagged": flagged})
        if flagged:
            report.warnings.append(f"Group '{name}' is rejected at {frr:.1%} against {overall:.1%} overall; review "
                                   "lighting rules for this group before shipping.")
    report.groups.insert(0, {"group": "ALL", "good_n": len(good), "frr": round(float(overall), 4), "flagged": False})
    return report


# ---- files ---------------------------------------------------------------------------------------------------
def read_labels(path: Path) -> List[Dict[str, str]]:
    """CSV with columns file,label[,group]. Labels: good, blurry, dark, overexposed, backlit (others are kept
    in the counts but not used)."""
    with Path(path).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    missing = {"file", "label"} - set(rows[0] if rows else {})
    if missing:
        raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
    return [{"file": r["file"], "label": r["label"].strip().lower(), "group": (r.get("group") or "").strip()}
            for r in rows]


def write_thresholds(report: CalibrationReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Quality gate thresholds calibrated at target FRR {report.target_frr:.1%} "
              f"from {report.counts}.\n# Generated by `liveness calibrate quality`; review the report before "
              "committing.\n")
    path.write_text(header + yaml.safe_dump(report.thresholds, sort_keys=True), encoding="utf-8")
