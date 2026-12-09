"""Service-to-service authentication for Backend-only endpoints.

Terminate mTLS at the ingress where possible; this API-key check is the application-level backstop.
"""
from __future__ import annotations

import hmac
from typing import Sequence


class AuthError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class ServiceKeyAuthenticator:
    def __init__(self, keys: Sequence[str], allow_unauthenticated: bool = False):
        self._keys = [k for k in keys if k]
        self._allow_unauthenticated = allow_unauthenticated

    def verify(self, presented: str | None) -> None:
        if not self._keys:
            if self._allow_unauthenticated:
                return
            raise AuthError(503, "Service authentication is not configured")
        if not presented or not any(hmac.compare_digest(presented, k) for k in self._keys):
            raise AuthError(401, "Invalid service credentials")
