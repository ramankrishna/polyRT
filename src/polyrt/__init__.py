"""polyrt — unified Python interface for LLMs across local and cloud backends."""

from __future__ import annotations

from .api import agenerate, amodels, astream, generate, models, stream
from .errors import (
    BackendError,
    ConfigurationError,
    NotSupportedError,
    PolyrtError,
    SchemaError,
)
from .protocol import SCHEMA, STREAMING, TOOLS, VISION, Backend
from .types import Message, Response, Schema, StreamEvent, ToolCall, Usage

__version__ = "0.1.0"

__all__ = [
    "SCHEMA",
    "STREAMING",
    "TOOLS",
    "VISION",
    "Backend",
    "BackendError",
    "ConfigurationError",
    "Message",
    "NotSupportedError",
    "PolyrtError",
    "Response",
    "Schema",
    "SchemaError",
    "StreamEvent",
    "ToolCall",
    "Usage",
    "__version__",
    "agenerate",
    "amodels",
    "astream",
    "generate",
    "models",
    "stream",
]
