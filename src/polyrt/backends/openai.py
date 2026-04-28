"""OpenAI backend.

Native async on top of :class:`openai.AsyncOpenAI`. Sync methods are bridged
through :mod:`polyrt.backends._base`.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any

from polyrt.errors import BackendError, ConfigurationError
from polyrt.protocol import SCHEMA, STREAMING, TOOLS, VISION
from polyrt.registry import register
from polyrt.schema import pydantic_to_json_schema
from polyrt.types import Message, Response, Schema, StreamEvent, Usage

from ._base import sync_from_async, sync_iter_from_async

if TYPE_CHECKING:
    from openai import AsyncOpenAI

_OPENAI_MODELS = ["gpt-5", "gpt-5-mini", "gpt-4.1", "gpt-4.1-mini", "o3", "o3-mini"]


def _to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert polyrt messages to OpenAI chat-completions format."""
    out: list[dict[str, Any]] = []
    for m in messages:
        content = _content_to_str(m.content)
        item: dict[str, Any] = {"role": m.role, "content": content}
        if m.name is not None:
            item["name"] = m.name
        if m.tool_call_id is not None and m.role == "tool":
            item["tool_call_id"] = m.tool_call_id
        out.append(item)
    return out


def _content_to_str(content: str | list[Any]) -> str:
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "".join(parts)


class OpenAIBackend:
    """Adapter for the OpenAI Python SDK."""

    name = "openai"

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as e:
            raise ConfigurationError(
                "OpenAI backend requires the 'openai' extra. "
                "Install with: pip install polyrt[openai]"
            ) from e

        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ConfigurationError(
                "OpenAI backend requires OPENAI_API_KEY env var or api_key argument."
            )
        kwargs: dict[str, Any] = {"api_key": key}
        if base_url is not None:
            kwargs["base_url"] = base_url
        self._client: AsyncOpenAI = AsyncOpenAI(**kwargs)

    # ------------------------------------------------------------------ async core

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
        """Generate a complete response (async, native)."""
        import openai

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": _to_openai_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop:
            kwargs["stop"] = stop
        if schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": pydantic_to_json_schema(schema, strict=True),
                    "strict": True,
                },
            }

        try:
            completion = await self._client.chat.completions.create(**kwargs)
        except openai.OpenAIError as e:
            raise BackendError("openai", str(e)) from e

        choice = completion.choices[0]
        text = choice.message.content or ""
        parsed: Any = None
        if schema is not None and text:
            parsed = schema.model_validate_json(text)

        usage = completion.usage
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)

        raw: dict[str, Any] = completion.model_dump() if hasattr(completion, "model_dump") else {}

        return Response(
            text=text,
            parsed=parsed,
            usage=Usage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
            ),
            raw=raw,
        )

    async def astream(
        self,
        messages: list[Message],
        *,
        model: str,
        schema: Schema | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream the response token-by-token (async, native)."""
        import openai

        if schema is not None:
            response = await self.agenerate(
                messages,
                model=model,
                schema=schema,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
            )
            yield StreamEvent(type="token", delta=response.text)
            yield StreamEvent(type="done", usage=response.usage)
            return

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": _to_openai_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if stop:
            kwargs["stop"] = stop

        in_tok = 0
        out_tok = 0
        try:
            stream_resp = await self._client.chat.completions.create(**kwargs)
            async for chunk in stream_resp:
                if getattr(chunk, "usage", None) is not None:
                    in_tok = int(getattr(chunk.usage, "prompt_tokens", 0) or 0)
                    out_tok = int(getattr(chunk.usage, "completion_tokens", 0) or 0)
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta is None:
                    continue
                text = getattr(delta, "content", None)
                if text:
                    yield StreamEvent(type="token", delta=text)
        except openai.OpenAIError as e:
            yield StreamEvent(type="error", error=str(e))
            return

        yield StreamEvent(
            type="done",
            usage=Usage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
            ),
        )

    async def amodels(self) -> list[str]:
        """Return the static model list."""
        return list(_OPENAI_MODELS)

    # ------------------------------------------------------------------ sync bridge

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
        """Synchronous wrapper around :meth:`agenerate`."""
        return sync_from_async(
            self.agenerate(
                messages,
                model=model,
                schema=schema,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
            )
        )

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
        """Synchronous wrapper around :meth:`astream`."""
        return sync_iter_from_async(
            lambda: self.astream(
                messages,
                model=model,
                schema=schema,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
            )
        )

    # ------------------------------------------------------------------ capabilities

    def supports(self, capability: str) -> bool:
        """OpenAI supports schema, tools, vision, and streaming."""
        return capability in {SCHEMA, TOOLS, VISION, STREAMING}

    def models(self) -> list[str]:
        """Return the static model list."""
        return list(_OPENAI_MODELS)


register("openai", OpenAIBackend)
