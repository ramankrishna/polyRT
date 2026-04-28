"""Schema conversion utilities: Pydantic <-> JSON Schema and parsing."""

from __future__ import annotations

import copy
import json
from typing import Any

from pydantic import BaseModel, ValidationError

from .errors import SchemaError


def pydantic_to_json_schema(schema: type[BaseModel], *, strict: bool = True) -> dict[str, Any]:
    """Convert a Pydantic class to a JSON Schema dict suitable for LLM structured outputs.

    When ``strict=True`` (the default), the result follows OpenAI Structured Outputs rules:

    * every property is required,
    * ``additionalProperties=False`` on every object,
    * all ``$ref`` references are inlined (no external ``$defs`` survive).

    When ``strict=False``, returns the Pydantic-native schema as-is, which is what
    Anthropic's tool input schema accepts.
    """
    raw = schema.model_json_schema()
    if not strict:
        return raw

    inlined = _inline_refs(raw)
    _strictify(inlined)
    return inlined


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Replace every ``$ref`` to a local ``$defs`` entry with the entry itself.

    Returns a fresh dict; does not mutate the input.
    """
    defs = schema.get("$defs", {})
    work = copy.deepcopy(schema)
    work.pop("$defs", None)

    def visit(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node and isinstance(node["$ref"], str):
                ref = node["$ref"]
                if ref.startswith("#/$defs/"):
                    name = ref.removeprefix("#/$defs/")
                    if name not in defs:
                        raise SchemaError(f"unresolved $ref: {ref}")
                    return visit(copy.deepcopy(defs[name]))
            return {k: visit(v) for k, v in node.items()}
        if isinstance(node, list):
            return [visit(v) for v in node]
        return node

    result = visit(work)
    if not isinstance(result, dict):
        raise SchemaError("schema root is not an object after inlining")
    return result


def _strictify(node: Any) -> None:
    """In-place: enforce additionalProperties=False and required-all on every object."""
    if isinstance(node, dict):
        if node.get("type") == "object" or "properties" in node:
            props = node.get("properties")
            if isinstance(props, dict):
                node["required"] = list(props.keys())
            node["additionalProperties"] = False
        for v in node.values():
            _strictify(v)
    elif isinstance(node, list):
        for v in node:
            _strictify(v)


def parse_response(text: str, schema: type[BaseModel]) -> BaseModel:
    """Parse a JSON text response into a Pydantic instance.

    Raises :class:`~polyrt.errors.SchemaError` on JSON or validation failure.
    The original exception is preserved as ``__cause__``.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise SchemaError(f"response is not valid JSON: {e}") from e

    try:
        return schema.model_validate(data)
    except ValidationError as e:
        raise SchemaError(f"response did not match schema {schema.__name__}: {e}") from e
