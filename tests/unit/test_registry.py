"""Unit tests for polyrt.registry."""

from __future__ import annotations

from typing import Any

import pytest

from polyrt import registry
from polyrt.errors import ConfigurationError


class _FakeBackend:
    name = "fake"

    def __init__(self, **_: Any) -> None:
        pass

    def generate(self, *_: Any, **__: Any) -> Any:
        raise NotImplementedError

    async def agenerate(self, *_: Any, **__: Any) -> Any:
        raise NotImplementedError

    def stream(self, *_: Any, **__: Any) -> Any:
        raise NotImplementedError

    async def astream(self, *_: Any, **__: Any) -> Any:
        raise NotImplementedError

    def supports(self, _capability: str) -> bool:
        return False

    def models(self) -> list[str]:
        return []

    async def amodels(self) -> list[str]:
        return []


def test_register_and_get(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(registry._FACTORIES, "fake", _FakeBackend)
    impl = registry.get("fake")
    assert isinstance(impl, _FakeBackend)


def test_list_backends_includes_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(registry._FACTORIES, "fake", _FakeBackend)
    assert "fake" in registry.list_backends()


def test_get_unknown_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # remove any cached "definitely_not_a_real_backend" registration
    monkeypatch.setattr(registry, "_FACTORIES", dict(registry._FACTORIES))
    registry._FACTORIES.pop("definitely_not_a_real_backend", None)
    with pytest.raises(ConfigurationError):
        registry.get("definitely_not_a_real_backend")


def test_get_imports_bundled_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Importing a bundled backend module is enough to register it."""
    import sys

    monkeypatch.setattr(registry, "_FACTORIES", dict(registry._FACTORIES))
    registry._FACTORIES.pop("claude", None)
    # Force the lazy import to actually re-execute the module body even if a
    # previous test already imported it.
    sys.modules.pop("polyrt.backends.claude", None)
    # claude requires ANTHROPIC_API_KEY, so we just check the factory becomes available.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-for-test")
    impl = registry.get("claude")
    assert getattr(impl, "name", None) == "claude"
