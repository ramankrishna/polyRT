"""Core types for polyrt: messages, content blocks, streaming events, responses."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant", "tool"]
"""Conversation role for a :class:`Message`."""

StreamEventType = Literal["token", "tool_call", "done", "error"]
"""Discriminator for a :class:`StreamEvent`."""

Schema = type[BaseModel]
"""A Pydantic model class used to constrain or parse model output."""


class _Frozen(BaseModel):
    """Base for all polyrt value types: frozen, no extras."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class TextBlock(_Frozen):
    """A block of plain text content."""

    type: Literal["text"] = Field(default="text", description="Discriminator: always 'text'.")
    text: str = Field(description="The text content of this block.")


class ImageBlock(_Frozen):
    """An image content block.

    v0.1: stub. Backends do not yet pass image content through.
    TODO: add base64/url variants and per-backend image marshalling in v0.2.
    """

    type: Literal["image"] = Field(default="image", description="Discriminator: always 'image'.")
    source: str = Field(description="Image source (URL or data URI). v0.1 placeholder.")


class AudioBlock(_Frozen):
    """An audio content block.

    v0.1: stub. Backends do not yet pass audio content through.
    TODO: add audio marshalling in v0.2.
    """

    type: Literal["audio"] = Field(default="audio", description="Discriminator: always 'audio'.")
    source: str = Field(description="Audio source (URL or data URI). v0.1 placeholder.")


ContentBlock = Annotated[
    TextBlock | ImageBlock | AudioBlock,
    Field(discriminator="type"),
]
"""A discriminated union of content blocks."""


class ToolCall(_Frozen):
    """A request from the model to invoke a tool."""

    id: str = Field(description="Backend-assigned identifier for this tool call.")
    name: str = Field(description="Name of the tool the model wants to call.")
    arguments: dict[str, Any] = Field(
        description="Arguments the model is passing to the tool, already JSON-decoded."
    )


class Message(_Frozen):
    """A single conversation message."""

    role: Role = Field(description="The role of the speaker for this message.")
    content: str | list[ContentBlock] = Field(
        description=("Either a plain string (the common case) or a list of typed content blocks.")
    )
    name: str | None = Field(
        default=None,
        description="Optional speaker name. Used by some backends for multi-agent setups.",
    )
    tool_calls: list[ToolCall] | None = Field(
        default=None,
        description="Tool calls produced by the assistant in this message, if any.",
    )
    tool_call_id: str | None = Field(
        default=None,
        description="If role='tool', the id of the tool call this message is responding to.",
    )


class Usage(_Frozen):
    """Token usage and (optional) cost estimate for a single response."""

    input_tokens: int = Field(description="Tokens consumed by the prompt.")
    output_tokens: int = Field(description="Tokens produced by the model.")
    total_tokens: int = Field(description="Sum of input and output tokens.")
    cost_usd: float | None = Field(
        default=None,
        description="Estimated cost in USD, if the backend reports it. None otherwise.",
    )


class StreamEvent(_Frozen):
    """A single event emitted while streaming a response."""

    type: StreamEventType = Field(description="Event discriminator.")
    delta: str | None = Field(
        default=None,
        description="Token text delta. Present when type='token'.",
    )
    tool_call: ToolCall | None = Field(
        default=None,
        description="Tool call. Present when type='tool_call'.",
    )
    error: str | None = Field(
        default=None,
        description="Human-readable error message. Present when type='error'.",
    )
    usage: Usage | None = Field(
        default=None,
        description="Token usage. Only present when type='done'.",
    )


class Response(_Frozen):
    """Complete response from a non-streaming generation call."""

    text: str = Field(description="The model's text output.")
    tool_calls: list[ToolCall] = Field(
        default_factory=list,
        description="Tool calls produced by the model, if any.",
    )
    parsed: BaseModel | None = Field(
        default=None,
        description="When a schema was supplied, the validated Pydantic instance. Else None.",
    )
    usage: Usage = Field(description="Token usage for this response.")
    raw: dict[str, Any] = Field(
        default_factory=dict,
        description="Backend-specific raw response payload, for callers that need details.",
    )


def coerce_messages(input: list[Message] | list[dict[str, Any]]) -> list[Message]:
    """Accept dicts as a convenience; convert to :class:`Message` instances.

    A list mixing dicts and Message objects is also accepted.
    """
    out: list[Message] = []
    for m in input:
        if isinstance(m, Message):
            out.append(m)
        elif isinstance(m, dict):
            out.append(Message.model_validate(m))
        else:
            raise TypeError(f"messages must contain Message or dict, got {type(m).__name__}")
    return out
