"""Cache responses by idempotency key."""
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


class RedisIdempotencyStore:
    """Redis-backed idempotency store for multiple workers."""

    def __init__(self, client, ttl_sec: int, prefix: str = "liveness:idem:"):
        self.r = client
        self._ttl = ttl_sec
        self._p = prefix

    @classmethod
    def from_url(cls, url: str, ttl_sec: int) -> "RedisIdempotencyStore":
        import redis

        return cls(redis.Redis.from_url(url), ttl_sec)

    def get(self, key: str, fp: str) -> Optional[Dict[str, Any]]:
        raw = self.r.get(self._p + key)
        if raw is None:
            return None
        item = json.loads(raw)
        if item["fp"] != fp:
            raise IdempotencyConflict(key)
        return item["response"]

    def put(self, key: str, fp: str, response: Dict[str, Any]) -> None:
        # NX ensures only the first worker stores a response.
        self.r.set(self._p + key, json.dumps({"fp": fp, "response": response}), ex=self._ttl, nx=True)
