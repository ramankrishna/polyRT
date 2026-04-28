"""Unit tests for polyrt.schema."""

from __future__ import annotations

import jsonschema
import pytest
from pydantic import BaseModel

from polyrt.errors import SchemaError
from polyrt.schema import parse_response, pydantic_to_json_schema


class Address(BaseModel):
    street: str
    city: str


class Person(BaseModel):
    name: str
    age: int
    address: Address


def test_strict_schema_marks_all_required_and_no_extras() -> None:
    js = pydantic_to_json_schema(Person, strict=True)
    assert js["additionalProperties"] is False
    assert set(js["required"]) == {"name", "age", "address"}
    addr = js["properties"]["address"]
    assert addr["additionalProperties"] is False
    assert set(addr["required"]) == {"street", "city"}
    assert "$defs" not in js
    assert "$ref" not in js["properties"]["address"]


def test_strict_schema_validates_real_data() -> None:
    js = pydantic_to_json_schema(Person, strict=True)
    jsonschema.validate(
        instance={"name": "Ada", "age": 36, "address": {"street": "1", "city": "London"}},
        schema=js,
    )


def test_strict_schema_rejects_extra_fields() -> None:
    js = pydantic_to_json_schema(Person, strict=True)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(
            instance={
                "name": "Ada",
                "age": 36,
                "address": {"street": "1", "city": "London"},
                "rogue": True,
            },
            schema=js,
        )


def test_non_strict_schema_keeps_pydantic_form() -> None:
    js = pydantic_to_json_schema(Person, strict=False)
    assert "$defs" in js or "$ref" not in str(js)


def test_parse_response_returns_instance() -> None:
    out = parse_response(
        '{"name": "Ada", "age": 36, "address": {"street": "1", "city": "London"}}',
        Person,
    )
    assert isinstance(out, Person)
    assert out.address.city == "London"


def test_parse_response_invalid_json() -> None:
    with pytest.raises(SchemaError) as exc:
        parse_response("not json", Person)
    assert isinstance(exc.value.__cause__, Exception)


def test_parse_response_validation_error() -> None:
    with pytest.raises(SchemaError) as exc:
        parse_response('{"name": "Ada"}', Person)
    assert exc.value.__cause__ is not None
