"""Backend registry: name -> factory lookup with lazy import."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any, cast

from .errors import ConfigurationError
from .protocol import Backend

_FACTORIES: dict[str, Callable[..., Any]] = {}
_ENTRY_POINTS_LOADED = False


def register(name: str, factory: Callable[..., Any]) -> None:
    """Register a backend factory under ``name``.

    Backends typically call this at the bottom of their module so that importing
    ``polyrt.backends.<name>`` is enough to make them available via :func:`get`.
    """
    _FACTORIES[name] = factory


def _load_entry_points() -> None:
    """Discover third-party backends declared as ``polyrt.backends`` entry points.

    Each entry point's ``load()`` should return a callable factory.
    """
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    _ENTRY_POINTS_LOADED = True
    eps = entry_points(group="polyrt.backends")
    for ep in eps:
        if ep.name in _FACTORIES:
            continue
        try:
            factory = ep.load()
        except ImportError:
            continue
        if callable(factory):
            _FACTORIES[ep.name] = factory


def get(name: str, **kwargs: Any) -> Backend:
    """Resolve and instantiate the backend registered under ``name``.

    Lookup order:

    1. Already-registered factories.
    2. Lazy import of ``polyrt.backends.<name>``; the module is expected to call
       :func:`register` on import.
    3. Third-party entry points in the ``polyrt.backends`` group.

    Raises :class:`~polyrt.errors.ConfigurationError` if the backend is unknown
    or if its optional dependency is missing.
    """
    if name not in _FACTORIES:
        try:
            importlib.import_module(f"polyrt.backends.{name}")
        except ImportError as e:
            _load_entry_points()
            if name not in _FACTORIES:
                raise ConfigurationError(
                    f"backend '{name}' could not be loaded. "
                    f"If it requires an optional extra, install it (e.g. "
                    f"`pip install polyrt[{name}]`). Original error: {e}"
                ) from e

    if name not in _FACTORIES:
        _load_entry_points()

    if name not in _FACTORIES:
        raise ConfigurationError(
            f"unknown backend '{name}'. Registered backends: {sorted(_FACTORIES)}"
        )

    factory = _FACTORIES[name]
    return cast(Backend, factory(**kwargs))


def list_backends() -> list[str]:
    """Return the names of currently registered backends.

    Note: this only reflects backends that have already been imported (or registered
    via entry points the first time :func:`get` was called for an unknown name).
    Backends bundled with polyrt are imported lazily on first :func:`get`, so they
    will not appear in this list until then.
    """
    return sorted(_FACTORIES)
