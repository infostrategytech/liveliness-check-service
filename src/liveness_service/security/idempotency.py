"""Idempotency cache: a retried request with the same key gets the original response.

The in-memory store works for a single worker. Use RedisIdempotencyStore (same interface) once the
service runs more than one worker or replica.
"""
from __future__ import annotations

import hashlib
import json
import time
from threading import Lock
from typing import Any, Dict, Optional, Protocol, Tuple


class IdempotencyConflict(Exception):
    """Same key reused with a different request body."""


class IdempotencyStore(Protocol):
    def get(self, key: str, fingerprint: str) -> Optional[Dict[str, Any]]: ...
    def put(self, key: str, fingerprint: str, response: Dict[str, Any]) -> None: ...


def fingerprint(body: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class InMemoryIdempotencyStore:
    def __init__(self, ttl_sec: int, max_items: int = 10_000):
        self._ttl = ttl_sec
        self._max = max_items
        self._items: Dict[str, Tuple[float, str, Dict[str, Any]]] = {}
        self._lock = Lock()

    def _evict(self, now: float) -> None:
        for k in [k for k, (exp, _, _) in self._items.items() if exp < now]:
            del self._items[k]
        while len(self._items) >= self._max:
            del self._items[next(iter(self._items))]

    def get(self, key: str, fp: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            item = self._items.get(key)
            if item is None or item[0] < time.time():
                return None
            if item[1] != fp:
                raise IdempotencyConflict(key)
            return item[2]

    def put(self, key: str, fp: str, response: Dict[str, Any]) -> None:
        with self._lock:
            now = time.time()
            self._evict(now)
            self._items[key] = (now + self._ttl, fp, response)
