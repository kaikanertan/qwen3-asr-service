# Repository Guidelines

## Project Structure & Module Organization

The application lives in `asr-service/`. Source code is under `asr-service/app/`: `api/` defines HTTP/WebSocket endpoints and compatibility adapters, `engines/` wraps model backends, `pipeline/` processes audio, `runtime/` owns tasks and streaming state, `web/` contains the bundled Vue-based UI, and `utils/` contains shared helpers. Tests mirror this layout in `asr-service/tests/unit/`; socket coverage also appears in `tests/integration/`. Keep public Chinese/English documentation paired under `docs/` (English files use the `_EN.md` suffix). Docker assets are in `docker/`.

## Build, Test, and Development Commands

Use Python 3.12 and work from the service directory:

```bash
cd asr-service
python3.12 -m venv venv
venv/bin/python -m pip install -r requirements.txt
venv/bin/python -m pip install -r requirements-test.txt
venv/bin/python -m pytest tests/unit -q
venv/bin/python -m app.main --web --enable-stream
```

`bash setup.sh` provides the interactive runtime setup; `bash start.sh --web` starts the standard service. Run `cd scripts/e2e && ./run.sh` for the isolated compatibility smoke test. Use `QWEN_VENV=venv-vllm bash start.sh --serve-mode vllm` only with the separate vLLM environment.

## Coding Style & Naming Conventions

Follow existing Python style: four-space indentation, `snake_case` functions and modules, `PascalCase` classes, and type hints for public boundaries. Keep modules focused on their ownership area and use dependency injection/mocks for runtime services. There is no repository formatter or linter configuration; preserve surrounding import order, line wrapping, and comment style.

Define every startup option once in `app/utils/arg_schema.py:ARG_SPECS`. Changes must also update `app/config.py`, `config.example.yaml`, and `tests/unit/utils/test_arg_schema.py`'s `LEGACY_DEFAULTS` snapshot. Keep compatibility mappings pure in `app/api/compat/mappers.py`; do not alter stable v2 WebSocket routes to add an upstream protocol.

## Testing Guidelines

Pytest uses `pytest-cov` by default (`--cov=app --cov-report=term-missing`). Name tests `test_<behavior>.py` and mirror the module under test. Do not load models, call the network, or wait on real time in unit tests; use fixtures such as `make_client`, `tm_factory`, and `make_wav` from `tests/conftest.py`. Run a focused test during iteration, then the relevant unit directory. Validate changed external compatibility or WebSocket contracts with the E2E smoke test.

## Commits, Pull Requests, and Configuration

Recent history follows Conventional Commits, for example `feat(scene): ...`, `fix(web): ...`, and `docs(release): ...`; use a relevant scope and Chinese body text where needed. Keep commits focused, describe behavioral and API changes in the PR, link the relevant issue, state tests run, and include UI screenshots for visual changes. Update `docs/api/` and `app/web/docs_site.py` registration for public contract/docs-center changes.

Never commit generated `config.yaml`, API keys, databases, models, logs, or caches. Test local clients with `NO_PROXY=127.0.0.1,localhost` when proxy variables are set.

## Agent skills

### Issue tracker

Issues and PRDs are tracked in GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical triage roles use their default label names. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout with root `CONTEXT.md` and `docs/adr/`. See `docs/agents/domain.md`.
