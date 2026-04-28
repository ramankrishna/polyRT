"""High-level entry points: ``generate``, ``stream``, async variants, and model listing."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

from .errors import SchemaError
from .protocol import Backend
from .registry import get
from .schema import parse_response
from .types import Message, Response, Schema, StreamEvent, coerce_messages


def _resolve(backend: str, **kwargs: Any) -> Backend:
    return get(backend, **kwargs)


def generate(
    backend: str,
    *,
    model: str,
    messages: list[Message] | list[dict[str, Any]],
    schema: Schema | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    stop: list[str] | None = None,
    **backend_kwargs: Any,
) -> Response:
    """Synchronously generate a complete response from ``backend``.

    Any ``backend_kwargs`` are forwarded to the backend factory the first time the
    backend is constructed (e.g. ``api_key=``, ``base_url=``).
    """
    msgs = coerce_messages(messages)
    impl = _resolve(backend, **backend_kwargs)
    response = impl.generate(
        msgs,
        model=model,
        schema=schema,
        max_tokens=max_tokens,
        temperature=temperature,
        stop=stop,
    )
    return _maybe_parse(response, schema)


async def agenerate(
    backend: str,
    *,
    model: str,
    messages: list[Message] | list[dict[str, Any]],
    schema: Schema | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    stop: list[str] | None = None,
    **backend_kwargs: Any,
) -> Response:
    """Asynchronously generate a complete response from ``backend``."""
    msgs = coerce_messages(messages)
    impl = _resolve(backend, **backend_kwargs)
    response = await impl.agenerate(
        msgs,
        model=model,
        schema=schema,
        max_tokens=max_tokens,
        temperature=temperature,
        stop=stop,
    )
    return _maybe_parse(response, schema)


def stream(
    backend: str,
    *,
    model: str,
    messages: list[Message] | list[dict[str, Any]],
    schema: Schema | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    stop: list[str] | None = None,
    **backend_kwargs: Any,
) -> Iterator[StreamEvent]:
    """Synchronously stream a response as :class:`StreamEvent` items."""
    msgs = coerce_messages(messages)
    impl = _resolve(backend, **backend_kwargs)
    return impl.stream(
        msgs,
        model=model,
        schema=schema,
        max_tokens=max_tokens,
        temperature=temperature,
        stop=stop,
    )


def astream(
    backend: str,
    *,
    model: str,
    messages: list[Message] | list[dict[str, Any]],
    schema: Schema | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    stop: list[str] | None = None,
    **backend_kwargs: Any,
) -> AsyncIterator[StreamEvent]:
    """Asynchronously stream a response as :class:`StreamEvent` items."""
    msgs = coerce_messages(messages)
    impl = _resolve(backend, **backend_kwargs)
    return impl.astream(
        msgs,
        model=model,
        schema=schema,
        max_tokens=max_tokens,
        temperature=temperature,
        stop=stop,
    )


def models(backend: str, **backend_kwargs: Any) -> list[str]:
    """Return the list of model identifiers known to ``backend``."""
    impl = _resolve(backend, **backend_kwargs)
    return impl.models()


async def amodels(backend: str, **backend_kwargs: Any) -> list[str]:
    """Async variant of :func:`models`."""
    impl = _resolve(backend, **backend_kwargs)
    return await impl.amodels()


def _maybe_parse(response: Response, schema: Schema | None) -> Response:
    """If the backend didn't already populate ``parsed``, parse from ``text``."""
    if schema is None or response.parsed is not None:
        return response
    if not response.text:
        raise SchemaError("backend returned empty text; cannot parse against schema")
    parsed = parse_response(response.text, schema)
    return response.model_copy(update={"parsed": parsed})
