"""FastAPI dependencies: thin accessors over the ServiceContainer stored on app.state."""
from __future__ import annotations

from typing import Any, Callable

from fastapi import Depends, Header, HTTPException, Request

from liveness_service.api.container import ServiceContainer
from liveness_service.core.exceptions import ModelUnavailableError
from liveness_service.security.auth import AuthError


def get_container(request: Request) -> ServiceContainer:
    return request.app.state.container


def component(name: str) -> Callable[..., Any]:
    """Dependency factory: resolves a container component, mapping missing models to 503."""

    def _dep(container: ServiceContainer = Depends(get_container)) -> Any:
        try:
            return getattr(container, name)
        except ModelUnavailableError as exc:
            raise HTTPException(503, f"Model unavailable: {exc}") from exc

    _dep.__name__ = f"get_{name}"
    return _dep


def require_service_key(x_service_key: str | None = Header(default=None),
                        container: ServiceContainer = Depends(get_container)) -> None:
    try:
        container.authenticator.verify(x_service_key)
    except AuthError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
