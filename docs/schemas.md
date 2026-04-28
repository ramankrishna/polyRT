# Schemas

polyrt uses [Pydantic v2](https://docs.pydantic.dev/) models as the schema
language. When you pass `schema=SomeModel`, polyrt asks the backend to constrain
its output to that schema and returns a validated instance on `Response.parsed`.

## How conversion works

`polyrt.schema.pydantic_to_json_schema(model, *, strict=...)` converts a Pydantic
class to a JSON Schema dict. There are two modes.

### `strict=True` (OpenAI Structured Outputs)

OpenAI's strict mode requires:

* every property listed in `required`,
* `additionalProperties: false` on every object,
* no `$ref` references — the schema must be self-contained.

polyrt enforces all three: it inlines `$defs`, then walks the tree marking every
object strict. Use this when feeding a JSON Schema to OpenAI's `response_format`.

### `strict=False` (Anthropic tool input)

Anthropic accepts the Pydantic-native schema as-is in a tool's `input_schema`.
The lenient mode returns the dict from `model.model_json_schema()` unchanged.
Use this when defining an Anthropic tool.

## Per-backend strategy

| Backend | Strategy |
| --- | --- |
| `claude` | Single tool with `tool_choice` forced to that tool. The tool's `input` is the parsed schema instance. |
| `openai` | `response_format={"type": "json_schema", "strict": true}` — constrained at decode time. |
| `mlx` | Not yet supported in v0.1. Raises `NotSupportedError`. |

## Parsing

`polyrt.schema.parse_response(text, model)` does the JSON-decode + validate dance
and raises `SchemaError` on failure (with the underlying `JSONDecodeError` or
`ValidationError` preserved as `__cause__`). The high-level `generate` /
`agenerate` calls do this for you when `schema=` is set; you can call
`parse_response` directly if you've collected a streamed response yourself.
