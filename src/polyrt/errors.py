"""Exception types raised by polyrt."""

from __future__ import annotations


class PolyrtError(Exception):
    """Base for all polyrt errors."""


class BackendError(PolyrtError):
    """Wrapper for any error from an underlying backend SDK.

    The original exception is always available via ``__cause__``.
    """

    def __init__(self, backend: str, message: str) -> None:
        self.backend = backend
        super().__init__(f"[{backend}] {message}")


class SchemaError(PolyrtError):
    """Raised when a response cannot be parsed against the requested schema."""


class NotSupportedError(PolyrtError):
    """Raised when a backend doesn't support a requested feature."""


class ConfigurationError(PolyrtError):
    """Raised when a backend is misconfigured.

    Common causes: missing API key, invalid model name, missing optional extras.
    """
