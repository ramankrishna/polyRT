"""Unit tests for the sync<->async bridge helpers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator

import pytest

from polyrt.backends._base import (
    async_from_sync,
    async_iter_from_sync,
    sync_from_async,
    sync_iter_from_async,
)


async def _coro(x: int) -> int:
    await asyncio.sleep(0)
    return x * 2


def test_sync_from_async_no_running_loop() -> None:
    assert sync_from_async(_coro(3)) == 6


@pytest.mark.asyncio
async def test_sync_from_async_inside_running_loop() -> None:
    """Calling sync_from_async while a loop runs should still work via worker thread."""
    result = await asyncio.to_thread(sync_from_async, _coro(5))
    assert result == 10


async def _agen(n: int) -> AsyncIterator[int]:
    for i in range(n):
        await asyncio.sleep(0)
        yield i


def test_sync_iter_from_async_yields_all() -> None:
    out = list(sync_iter_from_async(lambda: _agen(4)))
    assert out == [0, 1, 2, 3]


def test_sync_iter_from_async_empty() -> None:
    out = list(sync_iter_from_async(lambda: _agen(0)))
    assert out == []


def _slow(x: int) -> int:
    return x + 1


@pytest.mark.asyncio
async def test_async_from_sync_returns_value() -> None:
    assert await async_from_sync(lambda: _slow(7)) == 8


def _sync_iter(n: int) -> Iterator[int]:
    yield from range(n)


@pytest.mark.asyncio
async def test_async_iter_from_sync_yields_all() -> None:
    out: list[int] = []
    async for v in async_iter_from_sync(lambda: _sync_iter(3)):
        out.append(v)
    assert out == [0, 1, 2]


@pytest.mark.asyncio
async def test_async_iter_from_sync_empty() -> None:
    out: list[int] = []
    async for v in async_iter_from_sync(lambda: _sync_iter(0)):
        out.append(v)
    assert out == []
