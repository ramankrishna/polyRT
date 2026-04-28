# polyrt

Unified Python interface for LLMs across local and cloud backends.

## Install

```sh
pip install polyrt[anthropic]    # Claude
pip install polyrt[openai]       # GPT models
pip install polyrt[mlx]          # Apple Silicon local models
pip install polyrt[all]          # all of the above
```

Python 3.11 or newer.

## Your first call

```python
import polyrt

result = polyrt.generate(
    "claude",
    model="claude-haiku-4-5",
    messages=[{"role": "user", "content": "Say hello in one word."}],
    max_tokens=20,
)
print(result.text)
```

The first positional argument is the backend name. Everything else is keyword.
Messages can be plain dicts or `polyrt.Message` instances; both are accepted.

## What you get back

`polyrt.Response` is a frozen Pydantic model:

* `text: str` — the generated text.
* `tool_calls: list[ToolCall]` — populated when the model called a tool.
* `parsed: BaseModel | None` — populated when you passed a `schema`.
* `usage: Usage` — token counts.
* `raw: dict` — the backend-specific raw response, for callers that need details.

## Streaming

```python
for event in polyrt.stream("openai", model="gpt-4.1-mini", messages=[...]):
    if event.type == "token":
        print(event.delta, end="", flush=True)
    elif event.type == "done":
        print(event.usage)
```

`stream` and `astream` produce a sequence of `StreamEvent`. Always exactly one
terminal event: either `done` (with usage) or `error` (with a message).

## Async

`agenerate` and `astream` mirror the sync API. Use whichever suits your call site;
backends are implemented natively in one mode and bridged to the other.

## Next steps

* [Backends](backends.md) — per-backend caveats and how to add one.
* [Schemas](schemas.md) — how schema enforcement works under the hood.
