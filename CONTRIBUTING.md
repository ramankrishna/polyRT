# Contributing to polyrt

## Dev setup

```sh
git clone https://github.com/<your-org-or-user>/polyrt.git
cd polyrt
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev,anthropic,openai]
# Apple Silicon only:
pip install -e .[mlx]
```

## Running tests

```sh
pytest tests/unit              # default; no network, no API keys
pytest tests/integration -v    # requires ANTHROPIC_API_KEY / OPENAI_API_KEY / mlx
```

The integration suite skips any backend whose prerequisites are missing.

## Lint and typecheck

```sh
ruff check .
ruff format --check .
mypy src/polyrt
mypy tests/unit
```

CI runs the same commands; PRs must be green before merging.

## Branch and commit conventions

* Branch names: `feat/<thing>`, `fix/<thing>`, `docs/<thing>`.
* Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):
  * `feat: add foo backend`
  * `fix: handle empty stream from openai`
  * `docs: clarify schema strict-mode rules`
  * `refactor:` / `test:` / `chore:` as appropriate.

## PR checklist

* [ ] Unit tests cover new behavior
* [ ] Integration tests added when a backend changes user-visible behavior
* [ ] `ruff`, `mypy` pass locally
* [ ] `CHANGELOG.md` updated under the unreleased section
* [ ] Docstrings updated for any new public API

## Adding a new backend

A backend module must:

1. Define a class with the seven methods on `polyrt.Backend` plus a `name` attribute.
2. Raise `polyrt.ConfigurationError` for missing extras / API keys / bad config.
3. Wrap any exception from the underlying SDK in `polyrt.BackendError("<name>", ...)`,
   preserving the original via `__cause__`.
4. Call `polyrt.registry.register("<name>", YourBackend)` at the bottom of the module.
5. Ship at least:
   * one unit test verifying registration and capability flags,
   * one integration test gated on a credential environment variable.

See `src/polyrt/backends/claude.py` for a reference implementation.
