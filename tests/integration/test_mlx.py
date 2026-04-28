"""Integration tests for the MLX backend. Skipped unless mlx_lm is importable."""

from __future__ import annotations

import importlib.util
import os

import pytest
from pydantic import BaseModel

import polyrt
from polyrt.errors import NotSupportedError

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        importlib.util.find_spec("mlx_lm") is None,
        reason="mlx_lm not importable (requires Apple Silicon)",
    ),
]

MODEL = os.getenv("POLYRT_TEST_MLX_MODEL", "mlx-community/Qwen2.5-0.5B-Instruct-4bit")


def test_generate() -> None:
    r = polyrt.generate(
        "mlx",
        model=MODEL,
        messages=[{"role": "user", "content": "Say hello."}],
        max_tokens=20,
    )
    assert isinstance(r.text, str)


def test_stream() -> None:
    events = list(
        polyrt.stream(
            "mlx",
            model=MODEL,
            messages=[{"role": "user", "content": "Say hello."}],
            max_tokens=20,
        )
    )
    assert any(e.type == "token" for e in events)
    assert any(e.type == "done" for e in events)


class City(BaseModel):
    name: str


def test_schema_raises_not_supported() -> None:
    with pytest.raises(NotSupportedError):
        polyrt.generate(
            "mlx",
            model=MODEL,
            messages=[{"role": "user", "content": "Pick a city."}],
            schema=City,
            max_tokens=20,
        )
