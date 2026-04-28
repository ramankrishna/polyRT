"""Unit tests for polyrt.types."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from polyrt.types import (
    Message,
    Response,
    StreamEvent,
    TextBlock,
    ToolCall,
    Usage,
    coerce_messages,
)


def test_message_construct_with_string_content() -> None:
    m = Message(role="user", content="hello")
    assert m.role == "user"
    assert m.content == "hello"


def test_message_construct_with_blocks() -> None:
    m = Message(role="assistant", content=[TextBlock(text="hi")])
    assert isinstance(m.content, list)
    block = m.content[0]
    assert isinstance(block, TextBlock)
    assert block.text == "hi"


def test_message_is_frozen() -> None:
    m = Message(role="user", content="hello")
    with pytest.raises(ValidationError):
        m.role = "assistant"


def test_message_extra_forbidden() -> None:
    with pytest.raises(ValidationError):
        Message.model_validate({"role": "user", "content": "hi", "extra": 1})


def test_invalid_role_rejected() -> None:
    with pytest.raises(ValidationError):
        Message(role="bogus", content="x")  # type: ignore[arg-type]


def test_message_json_roundtrip() -> None:
    m = Message(role="user", content="hello", name="alice")
    raw = m.model_dump_json()
    restored = Message.model_validate_json(raw)
    assert restored == m


def test_response_json_roundtrip() -> None:
    r = Response(
        text="hi",
        usage=Usage(input_tokens=1, output_tokens=2, total_tokens=3),
    )
    restored = Response.model_validate_json(r.model_dump_json())
    assert restored == r


def test_stream_event_done_with_usage() -> None:
    e = StreamEvent(
        type="done",
        usage=Usage(input_tokens=1, output_tokens=1, total_tokens=2),
    )
    assert e.type == "done"
    assert e.usage is not None


def test_tool_call_arguments_preserved() -> None:
    tc = ToolCall(id="abc", name="search", arguments={"q": "polyrt", "k": 5})
    assert tc.arguments["q"] == "polyrt"
    blob = json.loads(tc.model_dump_json())
    assert blob["arguments"] == {"q": "polyrt", "k": 5}


def test_coerce_messages_accepts_message_list() -> None:
    msgs = [Message(role="user", content="a"), Message(role="assistant", content="b")]
    out = coerce_messages(msgs)
    assert out == msgs


def test_coerce_messages_accepts_dicts() -> None:
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    out = coerce_messages(msgs)
    assert all(isinstance(m, Message) for m in out)
    assert out[0].content == "a"


def test_coerce_messages_mixed() -> None:
    msgs: list[Any] = [
        {"role": "user", "content": "a"},
        Message(role="assistant", content="b"),
    ]
    out = coerce_messages(msgs)
    assert len(out) == 2
    assert out[1].role == "assistant"


def test_coerce_messages_rejects_garbage() -> None:
    bad: Any = [42]
    with pytest.raises(TypeError):
        coerce_messages(bad)
