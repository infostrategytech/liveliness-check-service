"""Quality-gate thresholds: code defaults, overridden by a calibrated YAML file when present."""
from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path
from typing import Optional

import yaml

from liveness_service.core.types import QualityConfig


def load_quality_config(path: Optional[Path]) -> QualityConfig:
    """QualityConfig from a calibrated YAML file; defaults when the file is absent. Unknown keys are refused."""
    if path is None or not Path(path).is_file():
        return QualityConfig()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    known = {f.name for f in fields(QualityConfig)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"{path}: unknown quality threshold(s) {sorted(unknown)}")
    return QualityConfig(**{**asdict(QualityConfig()), **data})
