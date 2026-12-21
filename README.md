# DataPulse AI

![DataPulse AI CI](https://github.com/DRUBO4722/datapulse-ai/actions/workflows/ci.yml/badge.svg)

An AI-powered data analytics and read-only SQL synthesis platform built with **FastAPI**, **PostgreSQL (pgvector)**, **Ollama (`qwen2.5-coder:7b`)**, and **SQLGlot** AST guardrails.

## Key Features
- **Local LLM SQL Synthesis:** Integrates Ollama (`qwen2.5-coder:7b`) with deterministic AST fallback.
- **Read-Only SQL Guardrails:** Validates generated queries using `sqlglot` to block destructive statements (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `CREATE`) and restrict access to allowed tables.
- **Data Contracts:** Enforces strict schema and business-margin validation via **Pydantic v2**.
- **CI/CD Pipeline:** Automated syntax checks (`compileall`) and lightweight guardrail/contract tests (`pytest`) via GitHub Actions.

## Project Structure
- `.github/workflows/ci.yml` — GitHub Actions CI pipeline
- `db/init/` — PostgreSQL + pgvector initialization
- `src/` — FastAPI app & AI/SQL services
- `tests/` — CI contract tests & local smoke tests
- `Dockerfile` & `docker-compose.yml`

## Quick Start (Local)

1. Start PostgreSQL + pgvector: `docker compose up -d`
2. Activate virtual environment: `source .venv/bin/activate`
3. Run lightweight CI tests: `pytest -q tests/test_ci_contracts.py`

## License
MIT
