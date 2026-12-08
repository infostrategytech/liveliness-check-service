"""Release gates: a model version ships only if its evaluation report passes every gate."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class GateResult:
    passed: bool
    failures: list[str] = field(default_factory=list)


class ReleaseGate:
    def __init__(self, gates: dict):
        self.gates = gates

    @classmethod
    def from_file(cls, path: Path) -> "ReleaseGate":
        return cls(yaml.safe_load(Path(path).read_text()))

    def check(self, report: dict) -> GateResult:
        fails = self._pad(report) if report.get("task") == "pad" else self._face_match(report)
        return GateResult(passed=not fails, failures=fails)

    def _face_match(self, rep: dict) -> list[str]:
        g, fails = self.gates["face_match"], []
        if rep["counts"]["impostor"] < g["min_impostor_pairs"]:
            fails.append(f"only {rep['counts']['impostor']} impostor pairs; need {g['min_impostor_pairs']}")
        if rep["at_target_fmr"]["fnmr"] > g["max_fnmr_at_target_fmr"]:
            fails.append(f"FNMR {rep['at_target_fmr']['fnmr']:.4f} > {g['max_fnmr_at_target_fmr']}")
        if rep["failure_to_acquire"]["rate"] > g["max_failure_to_acquire"]:
            fails.append(f"FTA {rep['failure_to_acquire']['rate']:.4f} > {g['max_failure_to_acquire']}")
        if rep["slice_fnmr_gap"] > g["max_slice_fnmr_gap"]:
            fails.append(f"demographic FNMR gap {rep['slice_fnmr_gap']:.4f} > {g['max_slice_fnmr_gap']}")
        return fails

    def _pad(self, rep: dict) -> list[str]:
        g = self.gates["pad"]
        bpcer = rep["at_target_apcer"]["bpcer"]
        return [f"BPCER {bpcer:.4f} > {g['max_bpcer_at_target_apcer']}"] if bpcer > g["max_bpcer_at_target_apcer"] else []
