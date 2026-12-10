"""Append-only JSONL record of every decision, without images or embeddings.

Feeds drift analysis, shadow-mode comparison and threshold recalibration. A path of "-" writes each record as
one JSON line to stdout instead of a file, so on ECS it lands in CloudWatch and survives task restarts.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class PredictionLogger:
    def __init__(self, path: Optional[Path]):
        self._stdout = path is not None and str(path) == "-"
        self._path = None if self._stdout else path
        self._lock = Lock()
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: Dict[str, Any]) -> None:
        if not (self._path or self._stdout):
            return
        line = json.dumps({"ts": round(time.time(), 3), **record}, separators=(",", ":"), default=str)
        if self._stdout:
            with self._lock:
                sys.stdout.write(line + "\n")
                sys.stdout.flush()
            return
        try:
            with self._lock, open(self._path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            logger.exception("prediction_log.write_failed")
