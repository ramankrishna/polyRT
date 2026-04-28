"""Unit tests for the runtime-checkable Backend protocol."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

from polyrt.protocol import Backend
from polyrt.types import Message, Response, Schema, StreamEvent, Usage


class _CompleteStub:
    name = "stub"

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
        return Response(text="", usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))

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
        return self.generate(messages, model=model)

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
        return iter([])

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
        for _ in []:
            yield _  # pragma: no cover

    def supports(self, capability: str) -> bool:
        return False

    def models(self) -> list[str]:
        return []

    async def amodels(self) -> list[str]:
        return []


class _IncompleteStub:
    """Missing astream and amodels."""

    name = "broken"

    def generate(self, *_: Any, **__: Any) -> Any:
        return None

    async def agenerate(self, *_: Any, **__: Any) -> Any:
        return None

    def stream(self, *_: Any, **__: Any) -> Any:
        return iter([])

    def supports(self, _capability: str) -> bool:
        return False

    def models(self) -> list[str]:
        return []


def test_complete_stub_is_backend() -> None:
    assert isinstance(_CompleteStub(), Backend)


def test_incomplete_stub_is_not_backend() -> None:
    assert not isinstance(_IncompleteStub(), Backend)
