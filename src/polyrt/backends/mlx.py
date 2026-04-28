"""MLX backend (Apple Silicon, via mlx-lm).

Native sync because :mod:`mlx_lm` exposes a sync API. Async methods are bridged
through :mod:`polyrt.backends._base`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

from polyrt.errors import BackendError, ConfigurationError, NotSupportedError
from polyrt.protocol import SCHEMA, STREAMING, TOOLS, VISION
from polyrt.registry import register
from polyrt.types import Message, Response, Schema, StreamEvent, Usage

from ._base import async_from_sync, async_iter_from_sync


def _messages_to_chat_dicts(messages: list[Message]) -> list[dict[str, Any]]:
    """Render polyrt messages as the simple role/content dicts mlx-lm expects."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m.content, str):
            content = m.content
        else:
            content = "".join(
                getattr(b, "text", "") for b in m.content if getattr(b, "type", None) == "text"
            )
        out.append({"role": m.role, "content": content})
    return out


class MLXBackend:
    """Adapter for mlx-lm on Apple Silicon."""

    name = "mlx"

    def __init__(self, *, model: str | None = None) -> None:
        try:
            import mlx_lm
        except ImportError as e:
            raise ConfigurationError(
                "MLX backend requires the 'mlx' extra (Apple Silicon only). "
                "Install with: pip install polyrt[mlx]"
            ) from e

        self._mlx_lm = mlx_lm
        self._loaded: tuple[str, Any, Any] | None = None
        if model:
            self._load(model)

    def _load(self, model_name: str) -> None:
        if self._loaded is not None and self._loaded[0] == model_name:
            return
        try:
            loaded: Any = self._mlx_lm.load(model_name)
        except Exception as e:
            raise BackendError("mlx", f"failed to load model {model_name!r}: {e}") from e
        m, tok = loaded
        self._loaded = (model_name, m, tok)

    def _build_prompt(self, messages: list[Message]) -> tuple[Any, str]:
        assert self._loaded is not None
        _, _, tok = self._loaded
        chat = _messages_to_chat_dicts(messages)
        prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        return tok, prompt

    # ------------------------------------------------------------------ sync core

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
        """Generate a complete response (sync, native)."""
        if schema is not None:
            raise NotSupportedError(
                "MLX backend does not yet support schema enforcement in v0.1. "
                "v0.2 will add support via outlines or lm-format-enforcer."
            )
        self._load(model)
        assert self._loaded is not None
        _, mlx_model, tok = self._loaded
        _, prompt = self._build_prompt(messages)

        try:
            text = self._mlx_lm.generate(mlx_model, tok, prompt=prompt, max_tokens=max_tokens)
        except Exception as e:
            raise BackendError("mlx", str(e)) from e

        if isinstance(text, str) and text.startswith(prompt):
            text = text[len(prompt) :]

        in_tok = len(tok.encode(prompt))
        out_tok = len(tok.encode(text)) if isinstance(text, str) else 0

        return Response(
            text=text if isinstance(text, str) else str(text),
            usage=Usage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
            ),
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
        """Stream the response token-by-token (sync, native)."""
        if schema is not None:
            raise NotSupportedError("MLX backend does not yet support schema enforcement in v0.1.")
        self._load(model)
        assert self._loaded is not None
        _, mlx_model, tok = self._loaded
        _, prompt = self._build_prompt(messages)

        in_tok = len(tok.encode(prompt))
        out_tok = 0
        try:
            for chunk in self._mlx_lm.stream_generate(
                mlx_model, tok, prompt=prompt, max_tokens=max_tokens
            ):
                text = getattr(chunk, "text", chunk)
                if not isinstance(text, str):
                    text = str(text)
                if text:
                    out_tok += 1
                    yield StreamEvent(type="token", delta=text)
        except Exception as e:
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

    def models(self) -> list[str]:
        """MLX has no fixed catalog: models are HuggingFace repo IDs loaded on demand.

        Returns an empty list; use any HF repo id with the ``model=`` kwarg.
        """
        return []

    # ------------------------------------------------------------------ async bridge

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
        """Asynchronous wrapper around :meth:`generate`."""
        return await async_from_sync(
            lambda: self.generate(
                messages,
                model=model,
                schema=schema,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
            )
        )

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
        """Asynchronous wrapper around :meth:`stream`."""
        return async_iter_from_sync(
            lambda: self.stream(
                messages,
                model=model,
                schema=schema,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
            )
        )

    async def amodels(self) -> list[str]:
        """Async variant of :meth:`models`."""
        return self.models()

    # ------------------------------------------------------------------ capabilities

    def supports(self, capability: str) -> bool:
        """MLX in v0.1 supports streaming only; no schema, tools, or vision."""
        if capability == STREAMING:
            return True
        if capability in {SCHEMA, TOOLS, VISION}:
            return False
        return False


register("mlx", MLXBackend)
