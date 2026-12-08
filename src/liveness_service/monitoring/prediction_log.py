"""Append-only JSONL record of every decision, without images or embeddings.

Feeds drift analysis, shadow-mode comparison and threshold recalibration.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class PredictionLogger:
    def __init__(self, path: Optional[Path]):
        self._path = path
        self._lock = Lock()
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: Dict[str, Any]) -> None:
        if not self._path:
            return
        line = json.dumps({"ts": round(time.time(), 3), **record}, separators=(",", ":"), default=str)
        try:
            with self._lock, open(self._path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            logger.exception("prediction_log.write_failed")
