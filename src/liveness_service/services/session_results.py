"""Deliver final results for expired liveness sessions."""
from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from liveness_service.security.signing import ResultSigner

logger = logging.getLogger(__name__)

Sender = Callable[[str, Dict[str, Any], Dict[str, str]], int]


def http_post_json(url: str, body: Dict[str, Any], headers: Dict[str, str], timeout: float = 5.0) -> int:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (URL comes from settings)
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code


class SessionResultReporter:
    def __init__(self, store, signer: ResultSigner, callback_url: Optional[str] = None,
                 callback_key: Optional[str] = None, sender: Sender = http_post_json,
                 max_retries: int = 5, recorder=None):
        self.store = store
        self.signer = signer
        self.callback_url = callback_url
        self.callback_key = callback_key
        self.sender = sender
        self.max_retries = max_retries
        self.recorder = recorder
        self._outbox: List[Dict[str, Any]] = []  # callbacks waiting for a retry: {"body", "tries", "next_at"}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def signed(self, view: Dict[str, Any]) -> Dict[str, Any]:
        payload = {**view, "event": "liveness.session.final"}
        return {**payload, "signature": self.signer.sign(payload)}

    def result(self, session_id: str) -> Optional[Dict[str, Any]]:
        view = self.store.session_result(session_id)
        return self.signed(view) if view else None

    def _deliver(self, body: Dict[str, Any]) -> bool:
        headers = {"Idempotency-Key": f"{body['session_id']}:{body['status']}"}
        if self.callback_key:
            headers["X-Service-Key"] = self.callback_key
        try:
            status = self.sender(self.callback_url, body, headers)
        except Exception as exc:  # network errors are retried, never raised into the sweeper
            logger.warning("session_result.callback_failed", extra={"session_id": body["session_id"], "error": str(exc)})
            return False
        return 200 <= status < 300 or status == 409  # 409: Backend already has it

    def sweep_once(self) -> int:
        """Send newly expired results and retry failed callbacks."""
        now = time.time()
        for view in self.store.claim_expired():
            body = self.signed(view)
            logger.info("session_result.expired", extra={"session_id": view["session_id"],
                                                         "kyc_session_id": view["kyc_session_id"]})
            if self.recorder is not None:
                self.recorder.liveness("expired", view, {"kyc_session_id": view["kyc_session_id"]})
            self._outbox.append({"body": body, "tries": 0, "next_at": now})
        if not self.callback_url:
            self._outbox.clear()  # nothing to push to; Backend reads results with the GET endpoint
            return 0
        sent, keep = 0, []
        for item in self._outbox:
            if item["next_at"] > now:
                keep.append(item)
                continue
            if self._deliver(item["body"]):
                sent += 1
                continue
            item["tries"] += 1
            if item["tries"] >= self.max_retries:
                logger.error("session_result.callback_gave_up", extra={"session_id": item["body"]["session_id"]})
                continue
            item["next_at"] = now + min(300, 5 * 2 ** item["tries"])
            keep.append(item)
        self._outbox = keep
        return sent

    def start(self, interval_sec: float) -> None:
        def loop():
            while not self._stop.wait(interval_sec):
                try:
                    self.sweep_once()
                except Exception:
                    logger.exception("session_result.sweep_failed")

        self._thread = threading.Thread(target=loop, name="session-expiry-sweeper", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
