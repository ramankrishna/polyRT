"""Integration tests for the Claude backend. Skipped without ANTHROPIC_API_KEY."""

from __future__ import annotations

import os

import pytest
from pydantic import BaseModel

import polyrt

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.getenv("ANTHROPIC_API_KEY"),
        reason="ANTHROPIC_API_KEY not set",
    ),
]


MODEL = "claude-haiku-4-5"


def test_sync_generate() -> None:
    r = polyrt.generate(
        "claude",
        model=MODEL,
        messages=[{"role": "user", "content": "Reply with the single word: pong."}],
        max_tokens=20,
    )
    assert "pong" in r.text.lower()
    assert r.usage.total_tokens > 0


async def test_async_generate() -> None:
    r = await polyrt.agenerate(
        "claude",
        model=MODEL,
        messages=[{"role": "user", "content": "Reply with the single word: pong."}],
        max_tokens=20,
    )
    assert "pong" in r.text.lower()


async def test_async_stream() -> None:
    saw_token = False
    saw_done = False
    async for event in polyrt.astream(
        "claude",
        model=MODEL,
        messages=[{"role": "user", "content": "Count to three."}],
        max_tokens=40,
    ):
        if event.type == "token":
            saw_token = True
        elif event.type == "done":
            saw_done = True
            assert event.usage is not None
    assert saw_token and saw_done


class City(BaseModel):
    name: str
    country: str


def test_sync_schema() -> None:
    r = polyrt.generate(
        "claude",
        model=MODEL,
        messages=[{"role": "user", "content": "Pick a famous city. Return its name and country."}],
        schema=City,
        max_tokens=200,
    )
    assert isinstance(r.parsed, City)
    assert r.parsed.name and r.parsed.country
