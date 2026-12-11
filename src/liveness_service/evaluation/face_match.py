"""Offline evaluation of the face match pipeline on labelled pairs.

Input CSV, one row per pair: image_a,image_b,label[,skin_tone,age_band,gender,device_tier,id_type,...]
image_a is the live capture, image_b the ID photo, label 1 for the same person and 0 otherwise.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

from liveness_service.evaluation import metrics as M
from liveness_service.evaluation.reports import git_commit, utc_now
from liveness_service.pipelines.face_match.decision import cosine_similarity, inconclusive_lower_bound
from liveness_service.pipelines.face_match.pipeline import FaceMatchPipeline


class FaceMatchEvaluator:
    def __init__(self, pipeline: FaceMatchPipeline, gates: dict, project_root: Path):
        self.pipeline = pipeline
        self.gates = gates
        self.project_root = project_root

    @staticmethod
    def load_pairs(path: Path) -> list[dict]:
        with open(path, newline="") as fh:
            return list(csv.DictReader(fh))

    def score(self, rows: list[dict], data_root: Path) -> list[dict]:
        cache: Dict[Tuple[str, str], tuple] = {}

        def emb(path: str, role: str):
            if (path, role) not in cache:
                cache[(path, role)] = self.pipeline.embed_image((data_root / path).read_bytes(), role)
            return cache[(path, role)]

        scored = []
        for row in rows:
            ea, qa = emb(row["image_a"], "selfie")
            eb, qb = emb(row["image_b"], "id_photo")
            score = cosine_similarity(ea, eb) if ea is not None and eb is not None else None
            fail = None if score is not None else (qa.issue or qb.issue)
            scored.append({**row, "label": int(row["label"]), "score": score,
                           "fta_reason": getattr(fail, "value", None)})
        return scored

    def report(self, scored: list[dict], candidate_thresholds: Sequence[float] = ()) -> dict:
        g = self.gates
        ok = [r for r in scored if r["score"] is not None]
        genuine = np.array([r["score"] for r in ok if r["label"] == 1])
        impostor = np.array([r["score"] for r in ok if r["label"] == 0])
        op = M.fnmr_at_fmr(genuine, impostor, g["target_fmr"])
        slices = {k: M.slice_rates(ok, k, op.threshold) for k in g.get("slice_keys", []) if any(r.get(k) for r in ok)}
        fta: Dict[str, int] = {}
        for r in scored:
            if r["fta_reason"]:
                fta[r["fta_reason"]] = fta.get(r["fta_reason"], 0) + 1
        margin = self.pipeline.inconclusive_margin
        candidates = []
        for threshold in candidate_thresholds:
            lower = inconclusive_lower_bound(threshold, margin)
            rates = M.rates_at(genuine, impostor, threshold)
            candidates.append({
                "threshold": threshold, "inconclusive_lower_bound": lower,
                "fmr": rates.fmr, "fnmr": rates.fnmr,
                "genuine_inconclusive_rate": float(np.mean((genuine >= lower) & (genuine < threshold))),
                "impostor_inconclusive_rate": float(np.mean((impostor >= lower) & (impostor < threshold))),
            })
        return {
            "task": "face_match",
            "model_version": self.pipeline.model_version,
            "git_commit": git_commit(self.project_root),
            "created_at": utc_now(),
            "counts": {"pairs": len(scored), "genuine": int(len(genuine)), "impostor": int(len(impostor))},
            "failure_to_acquire": {"rate": 1 - len(ok) / max(len(scored), 1), "reasons": fta},
            "recommended_threshold": op.threshold,
            "inconclusive_margin": margin,
            "candidate_thresholds": candidates,
            "at_target_fmr": {"target_fmr": g["target_fmr"], "fmr": op.fmr, "fnmr": op.fnmr},
            "min_measurable_fmr": M.min_measurable_fmr(len(impostor)),
            "eer": vars(M.eer(genuine, impostor)) if len(genuine) and len(impostor) else None,
            "slices": slices,
            "slice_fnmr_gap": max((M.max_gap(s, "fnmr", g.get("min_slice_size", 30)) for s in slices.values()),
                                  default=0.0),
        }

    @staticmethod
    def to_markdown(rep: dict) -> str:
        lines = [
            f"# Face match evaluation: {rep['model_version']}", "",
            f"Commit {rep['git_commit']}, {rep['created_at']}. Pairs {rep['counts']['pairs']} "
            f"(genuine {rep['counts']['genuine']}, impostor {rep['counts']['impostor']}).", "",
            f"Recommended threshold {rep['recommended_threshold']:.4f} at target FMR "
            f"{rep['at_target_fmr']['target_fmr']}: measured FMR {rep['at_target_fmr']['fmr']:.4f}, "
            f"FNMR {rep['at_target_fmr']['fnmr']:.4f}.",
            f"Smallest FMR this dataset can support: {rep['min_measurable_fmr']:.4g}.",
            f"Failure to acquire: {rep['failure_to_acquire']['rate']:.2%} {rep['failure_to_acquire']['reasons']}.", "",
        ]
        if rep.get("candidate_thresholds"):
            lines += ["## Candidate thresholds", "",
                      "| Threshold | Inconclusive from | FMR | FNMR | Genuine inconclusive | Impostor inconclusive |",
                      "| --- | --- | --- | --- | --- | --- |"]
            lines += [f"| {r['threshold']:.4f} | {r['inconclusive_lower_bound']:.4f} | {r['fmr']:.4f} | "
                      f"{r['fnmr']:.4f} | {r['genuine_inconclusive_rate']:.4f} | {r['impostor_inconclusive_rate']:.4f} |"
                      for r in rep["candidate_thresholds"]]
            lines.append("")
        for key, rows in rep["slices"].items():
            lines += [f"## By {key}", "", "| value | genuine | impostor | FNMR | FMR |", "| --- | --- | --- | --- | --- |"]
            lines += [f"| {v} | {r['n_genuine']} | {r['n_impostor']} | {r['fnmr']:.4f} | {r['fmr']:.4f} |"
                      for v, r in rows.items()]
            lines.append("")
        return "\n".join(lines)
