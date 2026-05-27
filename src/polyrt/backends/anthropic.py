"""Alias module: ``anthropic`` resolves to the Claude backend.

Many users reach for the vendor name ("anthropic") rather than the model family
name ("claude"). Importing this module registers :class:`ClaudeBackend` under
``"anthropic"`` so ``polyrt.get("anthropic")`` and ``polyrt.generate("anthropic", ...)``
work identically to their ``"claude"`` counterparts.
"""

from __future__ import annotations

from polyrt.registry import register

from .claude import ClaudeBackend

register("anthropic", ClaudeBackend)
