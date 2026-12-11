"""Bind each comparison key to its request and reserve processing across replicas."""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import dataclass
from threading import Lock
from typing import Any, Callable, Dict, Optional, Protocol

from redis.exceptions import WatchError


class IdempotencyConflict(Exception):
    """Same key reused with a different request body."""


class IdempotencyInProgress(Exception):
    """Another worker owns the comparison or the processing reservation was lost."""


@dataclass(frozen=True)
class Reservation:
    owner: str | None = None
    response: dict | None = None


class IdempotencyStore(Protocol):
    def reserve(self, key: str, fp: str) -> Reservation: ...
    def complete(self, key: str, fp: str, owner: str, response: dict) -> None: ...
    def release(self, key: str, fp: str, owner: str) -> None: ...
    def get(self, key: str, fingerprint: str) -> Optional[Dict[str, Any]]: ...
    def put(self, key: str, fingerprint: str, response: Dict[str, Any]) -> None: ...


def fingerprint(body: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class _IdempotencyOperations:
    def __init__(self, ttl_sec: int, lease_sec: int):
        self._ttl = ttl_sec
        self._lease = lease_sec

    def _update(self, key: str, change: Callable[[dict | None], tuple[dict | None, Any]]) -> Any:
        raise NotImplementedError

    @staticmethod
    def _check(item: dict | None, key: str, fp: str) -> None:
        if item is not None and item["fp"] != fp:
            raise IdempotencyConflict(key)

    def reserve(self, key: str, fp: str) -> Reservation:
        def change(item):
            self._check(item, key, fp)
            if item is not None:
                if item.get("response") is not None:
                    return None, Reservation(response=item["response"])
                if item.get("owner") and item["lease_until"] > time.time():
                    raise IdempotencyInProgress(key)
            owner = secrets.token_urlsafe(24)
            return {"fp": fp, "owner": owner, "lease_until": time.time() + self._lease}, Reservation(owner=owner)

        return self._update(key, change)

    def complete(self, key: str, fp: str, owner: str, response: dict) -> None:
        def change(item):
            self._check(item, key, fp)
            if item is None or item.get("owner") != owner:
                raise IdempotencyInProgress(key)
            return {"fp": fp, "response": response}, None

        self._update(key, change)

    def release(self, key: str, fp: str, owner: str) -> None:
        """Retain the fingerprint after an error; allow another owner to retry."""
        def change(item):
            if item is not None and item["fp"] == fp and item.get("owner") == owner:
                return {"fp": fp}, None
            return None, None

        self._update(key, change)

    # Preserve the existing get/put API for callers and older completed cache entries.
    def get(self, key: str, fp: str) -> dict | None:
        def change(item):
            self._check(item, key, fp)
            return None, item.get("response") if item is not None else None

        return self._update(key, change)

    def put(self, key: str, fp: str, response: dict) -> None:
        reservation = self.reserve(key, fp)
        if reservation.owner is not None:
            self.complete(key, fp, reservation.owner, response)


class InMemoryIdempotencyStore(_IdempotencyOperations):
    def __init__(self, ttl_sec: int, max_items: int = 10_000, lease_sec: int = 120):
        super().__init__(ttl_sec, lease_sec)
        self._max = max_items
        self._items: dict[str, tuple[float, dict]] = {}
        self._lock = Lock()

    def _update(self, key, change):
        with self._lock:
            now = time.time()
            for expired in [k for k, (expiry, _) in self._items.items() if expiry <= now]:
                del self._items[expired]
            item = self._items.get(key)
            updated, result = change(item[1] if item else None)
            if updated is not None:
                if item is None and len(self._items) >= self._max:
                    raise IdempotencyInProgress("Idempotency store is at capacity")
                ttl = max(self._ttl, self._lease) if updated.get("owner") else self._ttl
                self._items[key] = (now + ttl, updated)
            return result


class RedisIdempotencyStore(_IdempotencyOperations):
    """WATCH/MULTI atomically reserves a request and fences stale workers."""

    def __init__(self, client, ttl_sec: int, prefix: str = "liveness:idem:", lease_sec: int = 120):
        super().__init__(ttl_sec, lease_sec)
        self.r = client
        self._p = prefix

    @classmethod
    def from_url(cls, url: str, ttl_sec: int) -> "RedisIdempotencyStore":
        import redis

        return cls(redis.Redis.from_url(url), ttl_sec)

    def _update(self, key, change):
        redis_key = self._p + key
        for _ in range(8):
            try:
                with self.r.pipeline() as tx:
                    tx.watch(redis_key)
                    raw = tx.get(redis_key)
                    updated, result = change(json.loads(raw) if raw is not None else None)
                    if updated is not None:
                        ttl = max(self._ttl, self._lease) if updated.get("owner") else self._ttl
                        tx.multi()
                        tx.set(redis_key, json.dumps(updated), ex=ttl)
                        tx.execute()
                    return result
            except WatchError:
                continue
        raise IdempotencyInProgress(key)
