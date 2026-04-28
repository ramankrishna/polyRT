"""Sync<->async bridge helpers used by every backend.

Each backend is implemented natively in one mode (sync or async). The opposite
mode is provided by routing through these helpers, so callers always see a
consistent two-mode API regardless of how the backend SDK was written.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

T = TypeVar("T")


def sync_from_async(coro: Coroutine[Any, Any, T]) -> T:
    """Run an async coroutine from sync code, even when an event loop is already running.

    * No running loop in this thread: use :func:`asyncio.run`.
    * Running loop in this thread: dispatch to a worker thread that owns its own loop,
      so we never deadlock the caller's loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def sync_iter_from_async(agen_factory: Callable[[], AsyncIterator[T]]) -> Iterator[T]:
    """Convert an async iterator factory into a sync iterator using a dedicated loop.

    The factory is called once; the resulting async iterator is driven to completion
    on a fresh event loop owned by this generator.
    """
    loop = asyncio.new_event_loop()
    try:
        agen = agen_factory()
        while True:
            try:
                yield loop.run_until_complete(agen.__anext__())
            except StopAsyncIteration:
                return
    finally:
        loop.close()


async def async_from_sync(fn: Callable[[], T]) -> T:
    """Run a blocking sync call from async code via :func:`asyncio.to_thread`."""
    return await asyncio.to_thread(fn)


async def async_iter_from_sync(it_factory: Callable[[], Iterator[T]]) -> AsyncIterator[T]:
    """Wrap a sync iterator factory as an async iterator.

    One :func:`asyncio.to_thread` call per ``__next__`` keeps the event loop
    responsive while the underlying iterator blocks.
    """
    sync_it = await asyncio.to_thread(it_factory)
    sentinel: Any = object()
    while True:
        item = await asyncio.to_thread(lambda: next(sync_it, sentinel))
        if item is sentinel:
            return
        yield item
