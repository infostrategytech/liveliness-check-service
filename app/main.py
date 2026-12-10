
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_analyze import router as analyze_router
from app.api.routes_health import router as health_router
from app.api.routes_liveness import router as liveness_router
from app.api.routes_captures import router as captures_router
# from app.api.routes_frames import router as frames_router
from app.core.config import settings


WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def create_app() -> FastAPI:
    application = FastAPI(title=settings.APP_NAME)

    @application.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        return response

    application.include_router(health_router)
    application.include_router(analyze_router)
    application.include_router(liveness_router)
    application.include_router(captures_router)
    # application.include_router(frames_router)

    if WEB_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @application.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return application


app = create_app()
