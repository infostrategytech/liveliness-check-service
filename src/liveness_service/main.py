"""Application factory. Run with: liveness serve   (or uvicorn liveness_service.main:app)."""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from liveness_service import __version__
from liveness_service.api.container import ServiceContainer
from liveness_service.api.middleware import install_middleware
from liveness_service.api.routers import ALL_ROUTERS
from liveness_service.config.logging import configure_logging
from liveness_service.config.settings import Settings, get_settings


def create_app(settings: Optional[Settings] = None, container: Optional[ServiceContainer] = None) -> FastAPI:
    settings = settings or get_settings()
    container = container or ServiceContainer(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.WARMUP_ON_STARTUP:
            # Keep startup probes responsive while models warm up.
            threading.Thread(target=container.warmup, name="model-warmup", daemon=True).start()
        if settings.LIVENESS_EXPIRY_SWEEP_SEC > 0:
            try:
                container.session_results.start(settings.LIVENESS_EXPIRY_SWEEP_SEC)
            except Exception:  # a missing signing key must not stop the service; results stay readable by GET
                logging.getLogger(__name__).exception("session_result.sweeper_not_started")
        yield
        container.close()

    app = FastAPI(title=settings.APP_NAME, version=__version__, lifespan=lifespan)
    app.state.container = container
    install_middleware(app)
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
