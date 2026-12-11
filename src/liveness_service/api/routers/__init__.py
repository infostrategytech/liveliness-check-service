from liveness_service.api.routers import (
    analyze,
    captures,
    cms,
    demo,
    face_match,
    health,
    internal_liveness,
    ops,
    sessions,
)

ALL_ROUTERS = [health.router, analyze.router, captures.router, face_match.router, sessions.router, cms.router,
               ops.router, demo.router, internal_liveness.router]

__all__ = ["ALL_ROUTERS"]
