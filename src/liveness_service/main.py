"""Application factory. Run with: liveness serve   (or uvicorn liveness_service.main:app)."""
from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from typing import Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from liveness_service import __version__
from liveness_service.api.container import ServiceContainer
from liveness_service.api.middleware import install_middleware
from liveness_service.api.routers import ALL_ROUTERS
from liveness_service.config.logging import configure_logging
from liveness_service.config.settings import Settings, get_settings
from liveness_service.registry.model_registry import ModelRegistryError

logger = logging.getLogger(__name__)


def _check_registered_settings(settings: Settings) -> None:
    if not (
        settings.REDIS_URL and settings.LIVENESS_RESULT_CALLBACK_URL
        and settings.CAPTURE_RETENTION_DAYS and settings.CAPTURE_ENCRYPTION_KEY.get_secret_value()
        and settings.service_api_keys and (settings.BACKEND_SESSION_JWKS_URL or settings.BACKEND_SESSION_JWKS_PATH)
    ):
        raise RuntimeError("Registered liveness requires Redis, a callback URL, capture encryption and retention, "
                           "service authentication, and Backend verification keys")
    if settings.RESULT_SIGNING_ALG != "ES256":
        raise RuntimeError("Registered liveness requires ES256 callback signing")
    if not settings.RESULT_SIGNING_PRIVATE_KEY.get_secret_value() and (
        settings.RESULT_SIGNING_KEY_PATH is None or not settings.RESULT_SIGNING_KEY_PATH.is_file()
    ):
        raise RuntimeError("Registered liveness requires a persistent result signing key")
    if settings.BACKEND_SESSION_JWKS_PATH and not settings.BACKEND_SESSION_JWKS_PATH.is_file():
        raise RuntimeError("Configured Backend JWKS file is unavailable")
    allowed_schemes = {"http", "https"} if settings.ENVIRONMENT in {"dev", "development"} else {"https"}
    for url in (settings.LIVENESS_RESULT_CALLBACK_URL, settings.BACKEND_SESSION_JWKS_URL):
        if url and (urlsplit(url).scheme not in allowed_schemes or not urlsplit(url).hostname):
            raise RuntimeError("Invalid liveness callback or Backend JWKS URL")


async def _poll_liveness(worker, stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            await run_in_threadpool(worker.tick)
        except Exception:
            logger.exception("liveness.callback.worker_failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=1)
        except asyncio.TimeoutError:
            pass


def create_app(settings: Optional[Settings] = None, container: Optional[ServiceContainer] = None) -> FastAPI:
    settings = settings or get_settings()
    container = container or ServiceContainer(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        stop = asyncio.Event()
        poll = None
        try:
            if settings.REQUIRE_BACKEND_ATTESTATION and not settings.ENABLE_REGISTERED_LIVENESS:
                raise RuntimeError("Backend attestation requires registered liveness")
            if settings.ENABLE_REGISTERED_LIVENESS:
                _check_registered_settings(settings)
                await run_in_threadpool(container.redis.ping)
                _ = container.signer, container.capture_store
                poll = asyncio.create_task(_poll_liveness(container.liveness_callback_worker, stop))
            elif settings.LIVENESS_EXPIRY_SWEEP_SEC > 0:
                try:
                    container.session_results.start(settings.LIVENESS_EXPIRY_SWEEP_SEC)
                except Exception:
                    logger.exception("session_result.sweeper_not_started")
            if settings.WARMUP_ON_STARTUP:
                threading.Thread(target=container.warmup, name="model-warmup", daemon=True).start()
            yield
        finally:
            stop.set()
            if poll is not None:
                await poll
            container.close()

    app = FastAPI(title=settings.APP_NAME, version=__version__, lifespan=lifespan)
    app.state.container = container
    install_middleware(app)

    @app.exception_handler(ModelRegistryError)
    async def registry_unavailable(request: Request, exc: ModelRegistryError) -> JSONResponse:
        logger.error("model_registry.unavailable: %s", exc)
        return JSONResponse({"detail": "Model registry unavailable; see /api/ready"}, status_code=503)

    for router in ALL_ROUTERS:
        app.include_router(router)

    web_dir = settings.WEB_DIR
    if web_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(web_dir / "index.html")

    return app


def _default_app() -> FastAPI:
    s = get_settings()
    configure_logging(s.LOG_LEVEL, s.LOG_JSON)
    return create_app(s)


app = _default_app()
