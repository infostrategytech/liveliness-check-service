"""HTTP middleware: request ids, security headers and access logging."""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import FastAPI, Request

logger = logging.getLogger("liveness_service.access")


def install_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - start) * 1000
        response.headers.setdefault("X-Request-Id", request_id)
        response.headers.setdefault("Server-Timing", f"app;dur={elapsed:.1f}")
        path = request.url.path
        if path.startswith("/models/"):
            # Model files are large (the landmarker is ~4 MB) and change only with a registry version bump.
            response.headers.setdefault("Cache-Control", "public, max-age=86400")
        elif path.startswith("/static/"):
            response.headers.setdefault("Cache-Control", "no-cache")  # revalidate (304) instead of re-download
        else:
            response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        logger.info("%s %s %s %.1fms", request.method, request.url.path, response.status_code,
                    elapsed,
                    extra={"request_id": request_id, "status": response.status_code})
        return response
