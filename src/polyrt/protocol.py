"""The :class:`Backend` protocol every adapter must implement.

A backend is *runtime-checkable*: any object exposing the required methods and the
``name`` attribute is considered a backend, even if it does not inherit from this
class. This keeps third-party adapters loosely coupled.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Protocol, runtime_checkable

from .types import Message, Response, Schema, StreamEvent

SCHEMA = "schema"
"""Capability constant: the backend can constrain output to a JSON schema."""

TOOLS = "tools"
"""Capability constant: the backend supports tool/function calling."""

VISION = "vision"
"""Capability constant: the backend accepts image inputs."""

STREAMING = "streaming"
"""Capability constant: the backend supports incremental token streaming."""


@runtime_checkable
class Backend(Protocol):
    """The interface every polyrt backend implements."""

    name: str

    def generate(
        self,
        messages: list[Message],
        *,
        model: str,
        schema: Schema | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> Response:
        """Synchronously generate a complete response."""
        ...

    async def agenerate(
        self,
        messages: list[Message],
        *,
        model: str,
        schema: Schema | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> Response:
        """Asynchronously generate a complete response."""
        ...

    def stream(
        self,
        messages: list[Message],
        *,
        model: str,
        schema: Schema | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> Iterator[StreamEvent]:
        """Synchronously stream the response as :class:`StreamEvent` items."""
        ...

    def astream(
        self,
        messages: list[Message],
        *,
        model: str,
        schema: Schema | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Asynchronously stream the response as :class:`StreamEvent` items.

        Returns an async iterator directly. Implementations are typically async
        generator functions (``async def`` with ``yield``); calling such a function
        returns the iterator without an ``await``.
        """
        ...

    def supports(self, capability: str) -> bool:
        """Return True if the backend supports the given capability constant."""
        ...

    def models(self) -> list[str]:
        """Return a list of model identifiers this backend knows about."""
        ...

    async def amodels(self) -> list[str]:
        """Async variant of :meth:`models`."""
        ...
