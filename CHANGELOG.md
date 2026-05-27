# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1]

### Added

* `"anthropic"` is now accepted as an alias for the `"claude"` backend. Both
  `polyrt.get("anthropic")` and `polyrt.generate("anthropic", ...)` resolve to
  `ClaudeBackend`, matching the vendor name users often reach for first.
  (Closes #1.)

### Fixed

* `tests/unit/test_registry.py::test_get_imports_bundled_backend` no longer
  depends on `polyrt.backends.claude` being absent from `sys.modules`; it now
  forces a re-import so test order does not affect the result.

## [0.1.0]

### Added

* Public API: `generate`, `agenerate`, `stream`, `astream`, `models`, `amodels`.
* Pydantic value types: `Message`, `ToolCall`, `Response`, `StreamEvent`, `Usage`,
  `TextBlock` / `ImageBlock` / `AudioBlock` (text only in v0.1).
* Errors: `PolyrtError`, `BackendError`, `SchemaError`, `NotSupportedError`,
  `ConfigurationError`.
* Runtime-checkable `Backend` protocol with capability constants
  (`SCHEMA`, `TOOLS`, `VISION`, `STREAMING`).
* `polyrt.registry` for name-based backend lookup with lazy import and
  `polyrt.backends` entry-point discovery.
* Sync↔async bridge helpers (`_base.py`) so backends can implement either side
  natively and get the other for free.
* JSON-Schema utilities for Pydantic models: strict mode (OpenAI-compatible) and
  lenient mode (Anthropic-compatible).
* Backends: `claude` (Anthropic), `openai` (OpenAI), `mlx` (Apple Silicon).
* Examples: sync, async streaming, structured output.
* Unit tests for types, schema, registry, protocol, and bridge helpers.
* Integration test suites for each backend, gated on credentials / hardware.
* GitHub Actions CI on Python 3.11 and 3.12.

### Known limitations

* MLX does not yet support schema enforcement; raises `NotSupportedError`.
* `ImageBlock` and `AudioBlock` are stubs; backends do not yet pass non-text content.
* Token-count usage on streaming MLX is approximate.

[Unreleased]: https://github.com/ramankrishna/polyRT/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/ramankrishna/polyRT/releases/tag/v0.1.1
[0.1.0]: https://github.com/ramankrishna/polyRT/releases/tag/v0.1.0
