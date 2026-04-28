# Backends

## Bundled backends

### `claude` — Anthropic

* SDK: [`anthropic`](https://pypi.org/project/anthropic/).
* Auth: `ANTHROPIC_API_KEY` env var, or `api_key=` kwarg on the factory.
* Native mode: async (`AsyncAnthropic`); sync calls go through a thread bridge.
* Streaming with `schema` is buffered: the full response is collected first, then
  emitted as a single token event followed by `done`. Anthropic structured output
  uses tool-calling, which does not stream incrementally in the same way as text.
* `models()` returns a static list (`claude-opus-4-7`, `claude-sonnet-4-6`,
  `claude-haiku-4-5`).

### `openai` — OpenAI

* SDK: [`openai`](https://pypi.org/project/openai/).
* Auth: `OPENAI_API_KEY`, or `api_key=` kwarg.
* Native mode: async (`AsyncOpenAI`).
* Schema uses `response_format={"type": "json_schema", strict: true}`, so the
  schema must be expressible as a strict JSON Schema (every property required,
  no extras). polyrt's `pydantic_to_json_schema(..., strict=True)` handles this.
* Streaming usage is requested via `stream_options={"include_usage": True}` and
  reported in the final chunk.
* `models()` returns a static list of common model ids; you can pass any model id
  the OpenAI API accepts.

### `mlx` — Apple Silicon

* SDK: [`mlx-lm`](https://pypi.org/project/mlx-lm/).
* Loads any HuggingFace repo id on demand; model name is just a string.
* Native mode: sync; async calls are bridged to a worker thread.
* v0.1 does **not** support schema enforcement; passing `schema=` raises
  `NotSupportedError`. v0.2 is planned to integrate `outlines` or
  `lm-format-enforcer`.
* Token counts on streaming are approximate (one increment per emitted chunk).

## Adding a new backend

A backend is anything that satisfies the `polyrt.Backend` protocol. The protocol
is `runtime_checkable`, so you do not need to inherit; duck typing is enough.

### The contract

Define a class with a string `name` attribute and these methods:

```python
def generate(self, messages, *, model, schema=None,
             max_tokens=2048, temperature=0.0, stop=None) -> Response: ...
async def agenerate(...) -> Response: ...
def stream(...) -> Iterator[StreamEvent]: ...
async def astream(...) -> AsyncIterator[StreamEvent]: ...
def supports(self, capability: str) -> bool: ...
def models(self) -> list[str]: ...
async def amodels(self) -> list[str]: ...
```

Use `polyrt.backends._base` to bridge sync and async:

```python
from polyrt.backends._base import sync_from_async, sync_iter_from_async

def generate(self, messages, **kw):
    return sync_from_async(self.agenerate(messages, **kw))
```

### Errors

* Missing extras or bad config → `ConfigurationError`.
* Anything raised by the underlying SDK → wrap with `BackendError("<name>", str(e))`
  and let the original ride along as `__cause__`.
* Capability the backend cannot meet → `NotSupportedError`.

### Registration

Bundled backends register themselves at module import:

```python
from polyrt.registry import register
register("yourname", YourBackend)
```

Third-party packages should expose their factory as a `polyrt.backends` entry
point so that `polyrt.get("yourname")` finds it without an explicit import:

```toml
[project.entry-points."polyrt.backends"]
yourname = "yourpkg.backend:YourBackend"
```

### Tests

Ship at least:

* a unit test that registers a stub via `polyrt.registry.register` and verifies
  capability flags;
* an integration test gated on a credential env var or hardware availability.
