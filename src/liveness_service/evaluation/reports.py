"""Writes evaluation reports with provenance (model version, git commit, time)."""
from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Optional


def git_commit(cwd: Path) -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=cwd, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class ReportWriter:
    def __init__(self, root: Path):
        self.root = root

    def write(self, task: str, model_version: str, report: dict, markdown: Optional[str] = None,
              rows: Optional[list[dict]] = None) -> Path:
        safe_version = model_version.replace(":", "_").replace("+", "_")
        out = self.root / "eval" / task / safe_version / time.strftime("%Y%m%dT%H%M%S")
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(report, indent=2))
        if markdown:
            (out / "report.md").write_text(markdown)
        if rows:
            with open(out / "scores.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        return out
