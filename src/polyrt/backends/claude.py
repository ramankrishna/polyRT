"""Anthropic Claude backend.

Native async on top of :class:`anthropic.AsyncAnthropic`. Sync methods are bridged
through :mod:`polyrt.backends._base`.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any

from polyrt.errors import BackendError, ConfigurationError
from polyrt.protocol import SCHEMA, STREAMING, TOOLS, VISION
from polyrt.registry import register
from polyrt.schema import pydantic_to_json_schema
from polyrt.types import Message, Response, Schema, StreamEvent, ToolCall, Usage

from ._base import sync_from_async, sync_iter_from_async

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic

_CLAUDE_MODELS = ["claude-opus-4-7", "claude-sonnet-4-6", "claude-haiku-4-5"]


def _to_anthropic_messages(
    messages: list[Message],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Split out the system prompt and convert the rest to Anthropic message dicts."""
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []
    for m in messages:
        content = _content_to_str(m.content)
        if m.role == "system":
            system_parts.append(content)
        elif m.role in ("user", "assistant"):
            out.append({"role": m.role, "content": content})
        elif m.role == "tool":
            out.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": m.tool_call_id or "",
                            "content": content,
                        }
                    ],
                }
            )
    system = "\n\n".join(system_parts) if system_parts else None
    return system, out


def _content_to_str(content: str | list[Any]) -> str:
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "".join(parts)


class ClaudeBackend:
    """Adapter for the Anthropic Python SDK."""

    name = "claude"

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None) -> None:
        try:
            from anthropic import AsyncAnthropic
        except ImportError as e:
            raise ConfigurationError(
                "Claude backend requires the 'anthropic' extra. "
                "Install with: pip install polyrt[anthropic]"
            ) from e

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ConfigurationError(
                "Claude backend requires ANTHROPIC_API_KEY env var or api_key argument."
            )
        kwargs: dict[str, Any] = {"api_key": key}
        if base_url is not None:
            kwargs["base_url"] = base_url
        self._client: AsyncAnthropic = AsyncAnthropic(**kwargs)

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
        import anthropic

        system, anth_messages = _to_anthropic_messages(messages)
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": anth_messages,
            "temperature": temperature,
        }
        if system is not None:
            kwargs["system"] = system
        if stop:
            kwargs["stop_sequences"] = stop

        if schema is not None:
            tool_name = schema.__name__
            kwargs["tools"] = [
                {
                    "name": tool_name,
                    "description": (schema.__doc__ or f"Return a {tool_name} object.").strip(),
                    "input_schema": pydantic_to_json_schema(schema, strict=False),
                }
            ]
            kwargs["tool_choice"] = {"type": "tool", "name": tool_name}

        try:
            msg = await self._client.messages.create(**kwargs)
        except anthropic.APIError as e:
            raise BackendError("claude", str(e)) from e

        return self._build_response(msg, schema)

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
        import anthropic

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

        system, anth_messages = _to_anthropic_messages(messages)
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": anth_messages,
            "temperature": temperature,
        }
        if system is not None:
            kwargs["system"] = system
        if stop:
            kwargs["stop_sequences"] = stop

        input_tokens = 0
        output_tokens = 0
        try:
            async with self._client.messages.stream(**kwargs) as stream_ctx:
                async for event in stream_ctx:
                    etype = getattr(event, "type", None)
                    if etype == "content_block_delta":
                        delta = getattr(event, "delta", None)
                        if delta is not None and getattr(delta, "type", None) == "text_delta":
                            yield StreamEvent(type="token", delta=delta.text)
                    elif etype == "message_delta":
                        usage = getattr(event, "usage", None)
                        if usage is not None:
                            output_tokens = getattr(usage, "output_tokens", output_tokens)
                    elif etype == "message_start":
                        msg = getattr(event, "message", None)
                        usage = getattr(msg, "usage", None) if msg is not None else None
                        if usage is not None:
                            input_tokens = getattr(usage, "input_tokens", input_tokens)
        except anthropic.APIError as e:
            yield StreamEvent(type="error", error=str(e))
            return

        yield StreamEvent(
            type="done",
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
        )

    async def amodels(self) -> list[str]:
        """Return the static model list."""
        return list(_CLAUDE_MODELS)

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
        """Claude supports schema, tools, vision, and streaming."""
        return capability in {SCHEMA, TOOLS, VISION, STREAMING}

    def models(self) -> list[str]:
        """Return the static model list."""
        return list(_CLAUDE_MODELS)

    # ------------------------------------------------------------------ helpers

    def _build_response(self, msg: Any, schema: Schema | None) -> Response:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        parsed: Any = None

        for block in getattr(msg, "content", []) or []:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(getattr(block, "text", ""))
            elif btype == "tool_use":
                name = getattr(block, "name", "")
                args = getattr(block, "input", {}) or {}
                tool_calls.append(ToolCall(id=getattr(block, "id", ""), name=name, arguments=args))
                if schema is not None and name == schema.__name__:
                    parsed = schema.model_validate(args)

        text = "".join(text_parts)
        if schema is not None and parsed is not None and not text:
            text = json.dumps(parsed.model_dump(), default=str)

        usage_obj = getattr(msg, "usage", None)
        in_tok = int(getattr(usage_obj, "input_tokens", 0) or 0)
        out_tok = int(getattr(usage_obj, "output_tokens", 0) or 0)

        raw: dict[str, Any] = msg.model_dump() if hasattr(msg, "model_dump") else {}

        return Response(
            text=text,
            tool_calls=tool_calls,
            parsed=parsed,
            usage=Usage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
            ),
            raw=raw,
        )


register("claude", ClaudeBackend)
register("anthropic", ClaudeBackend)
