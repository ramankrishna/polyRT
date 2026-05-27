"""Tests for the ``anthropic`` alias of the ``claude`` backend."""

from __future__ import annotations

import importlib

import pytest

from polyrt import registry
from polyrt.backends.claude import ClaudeBackend


def test_anthropic_alias_resolves_to_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    """`get("anthropic")` should construct the same backend class as `get("claude")`."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-for-test")
    # Ensure the alias module has run at least once.
    importlib.import_module("polyrt.backends.anthropic")

    impl = registry.get("anthropic")

    assert isinstance(impl, ClaudeBackend)
    # The backend keeps its canonical name; alias is only a lookup key.
    assert impl.name == "claude"


def test_anthropic_and_claude_use_same_factory() -> None:
    """Both names must point at the identical factory callable, not a copy."""
    # Both bundled modules eagerly register on import.
    importlib.import_module("polyrt.backends.claude")
    importlib.import_module("polyrt.backends.anthropic")

    assert "claude" in registry._FACTORIES
    assert "anthropic" in registry._FACTORIES
    assert registry._FACTORIES["anthropic"] is registry._FACTORIES["claude"]


def test_alias_module_registers_on_import() -> None:
    """Importing ``polyrt.backends.anthropic`` alone must register the alias."""
    # Drop the entry, then force a re-execution of the alias module body.
    registry._FACTORIES.pop("anthropic", None)
    alias_mod = importlib.import_module("polyrt.backends.anthropic")
    importlib.reload(alias_mod)

    assert "anthropic" in registry._FACTORIES
    assert registry._FACTORIES["anthropic"] is ClaudeBackend


def test_alias_appears_in_list_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the alias module has been imported, the name should show up in `list_backends`."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-for-test")
    importlib.import_module("polyrt.backends.anthropic")
    registry.get("anthropic")

    assert "anthropic" in registry.list_backends()
