"""Domain exceptions shared across layers."""


class LivenessServiceError(Exception):
    """Base class for errors raised by this package."""


class ModelUnavailableError(LivenessServiceError):
    """A model the request needs is not installed, not pinned or not cleared for this environment."""
