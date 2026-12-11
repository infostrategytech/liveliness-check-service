"""Poll the persistent callback outbox. Multiple API workers can poll the same queue."""
from __future__ import annotations

import json
import logging

import httpx
from redis.exceptions import WatchError

from liveness_service.services.registered_liveness import CALLBACK_WINDOW, redis_text, utc_timestamp

logger = logging.getLogger(__name__)
LEASE_SECONDS = 60


class LivenessCallbackWorker:
    def __init__(self, registered, signer, url: str, client: httpx.Client | None = None, callback_key: str | None = None):
        self.registered = registered
        self.redis = registered.redis
        self.signer = signer
        self.url = url
        self.client = client or httpx.Client(timeout=5, follow_redirects=False)
        self.callback_key = callback_key

    def tick(self) -> None:
        self.registered.expire_due()
        for event_id in self.redis.zrangebyscore(
            self.registered.outbox, "-inf", self.registered.clock(), start=0, num=5,
        ):
            event_id = redis_text(event_id)
            event = self._claim(event_id)
            if event:
                self._deliver(event_id, event)

    def _claim(self, event_id: str) -> dict | None:
        event_key = self.registered.prefix + "event:" + event_id
        queue = self.registered.outbox
        try:
            with self.redis.pipeline() as tx:
                tx.watch(event_key, queue)
                raw = tx.get(event_key)
                due = tx.zscore(queue, event_id)
                now = self.registered.clock()
                if due is None or due > now:
                    return None
                event = json.loads(raw) if raw else None
                tx.multi()
                if event is None or now >= event["created_at"] + CALLBACK_WINDOW:
                    tx.delete(event_key)
                    tx.zrem(queue, event_id)
                    tx.execute()
                    if event:
                        logger.error("liveness.callback.expired event_id=%s", event_id)
                    return None
                event["tries"] += 1
                tx.set(event_key, json.dumps(event))
                tx.zadd(queue, {event_id: now + LEASE_SECONDS})
                tx.execute()
                return event
        except WatchError:
            return None

    def _deliver(self, event_id: str, event: dict) -> None:
        body = event["body"]
        delivered_at = int(self.registered.clock())
        signature = self.signer.sign(body, issued_at=delivered_at)
        headers = {
            "X-Event-Id": event_id,
            "X-Timestamp": utc_timestamp(delivered_at),
            "X-Signature": signature,
        }
        if self.callback_key:
            headers["X-Service-Key"] = self.callback_key
        delivered = False
        try:
            response = self.client.post(self.url, json={**body, "signature": signature}, headers=headers)
            delivered = response.is_success
            if not delivered:
                logger.warning("liveness.callback.rejected event_id=%s status=%s", event_id, response.status_code)
        except httpx.HTTPError:
            logger.warning("liveness.callback.unavailable event_id=%s", event_id)
        self._acknowledge(event_id, event, delivered)

    def _acknowledge(self, event_id: str, event: dict, delivered: bool) -> None:
        event_key = self.registered.prefix + "event:" + event_id
        queue = self.registered.outbox
        try:
            with self.redis.pipeline() as tx:
                tx.watch(event_key)
                raw = tx.get(event_key)
                if raw is None or json.loads(raw)["tries"] != event["tries"]:
                    return
                tx.multi()
                if delivered:
                    tx.delete(event_key)
                    tx.zrem(queue, event_id)
                else:
                    delay = min(2 ** min(event["tries"], 9), 300)
                    due = min(self.registered.clock() + delay, event["created_at"] + CALLBACK_WINDOW)
                    tx.zadd(queue, {event_id: due})
                tx.execute()
        except WatchError:
            pass  # A different worker reclaimed the item after the lease.

    def close(self) -> None:
        self.client.close()
