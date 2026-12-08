"""Offline PAD evaluation (ISO/IEC 30107-3 style).

Input CSV: image,label,species   label is live|attack; species names the attack (print, replay, mask...).
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from liveness_service.evaluation import metrics as M
from liveness_service.evaluation.reports import git_commit, utc_now
from liveness_service.inference.pad_model import PassivePADModel


class PadEvaluator:
    def __init__(self, pad_model: PassivePADModel, gates: dict, project_root: Path):
        self.pad = pad_model
        self.gates = gates
        self.project_root = project_root

    def score(self, samples_csv: Path, data_root: Path) -> tuple[np.ndarray, dict[str, list[float]]]:
        live, attacks = [], defaultdict(list)
        with open(samples_csv, newline="") as fh:
            for row in csv.DictReader(fh):
                s = self.pad.evaluate_frame((data_root / row["image"]).read_bytes())["live_score"]
                if row["label"] == "live":
                    live.append(s)
                else:
                    attacks[row.get("species") or "unknown"].append(s)
        return np.array(live), dict(attacks)

    def report(self, live: np.ndarray, attacks: dict[str, list[float]]) -> dict:
        return {
            "task": "pad",
            "model_version": self.pad.model_version,
            "git_commit": git_commit(self.project_root),
            "created_at": utc_now(),
            "counts": {"live": int(len(live)), **{k: len(v) for k, v in attacks.items()}},
            "at_configured_live_threshold": M.apcer_bpcer(live, attacks, self.pad.live_threshold),
            "at_target_apcer": M.bpcer_at_apcer(live, attacks, self.gates["target_apcer"]),
        }
