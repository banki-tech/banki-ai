# BankiHub AI Service (`banki-ai` — Ask Nour)

Standalone **Python + FastAPI** microservice powering **Ask Nour**, BankiHub's AI banking assistant for Egypt.

## Architecture

```
banki-web / Mobile
       │  POST /api/v1/agent/chat
       ▼
Laravel `api` (Tenancy + Validation + Rate Limit `throttle:agent-chat`)
       │  POST /v1/chat  (X-Internal-Token)
       ▼
banki-ai (FastAPI on 127.0.0.1:8002)
   ├── GET /api/v1/internal/ai/catalog   ──► Laravel (read-only, TTL-cached)
   ├── GET /api/v1/internal/ai/knowledge ──► Laravel (read-only, TTL-cached)
   └── POST /v1/chat/completions         ──► FreeLLMAPI / LiteLLM (127.0.0.1:3001/v1)
```

### Core Modules (`app/`)
- `app/main.py` — FastAPI entrypoint (`GET /health`, `POST /v1/chat` guarded by `X-Internal-Token`).
- `app/agent/loop.py` — System prompt (with category slugs inlined), tool-calling loop (`max_steps=4`), total deadline budget, `NumberGuard` retry, slug recovery, plain-text cleanup, bilingual disclaimer.
- `app/agent/toolbox.py` — 7 tools: `list_categories`, `search_products`, `get_product`, `compare_products`, `loan_installment`, `deposit_return`, `search_knowledge`.
- `app/agent/pii_scrubber.py` — Redacts Egyptian national IDs, phone numbers (Latin & Arabic digits), emails, IBANs, and Luhn-valid cards before prompts leave to external LLMs.
- `app/agent/number_guard.py` — Blocks hallucinated rates/fees/amounts that never appeared in tool results or the customer's message.
- `app/agent/calculators.py` — Declining-balance loan installment and simple-interest deposit return in code.
- `app/data/product_index.py` — Filtering, numeric/text matching, interest-rate sorting, bank diversification, and comparison.
- `app/data/knowledge_index.py` — Arabic-normalized keyword search over FAQs, glossary terms, and articles (ready to upgrade to embeddings/RAG without changing the tool contract).
- `app/data/backend_client.py` — Fetches & TTL-caches catalog/knowledge from Laravel `/internal/ai/*` or local JSON snapshots (`CATALOG_SNAPSHOT_PATH` / `KNOWLEDGE_SNAPSHOT_PATH`) for offline AI development.
- `app/llm/client.py` — Async OpenAI-compatible Chat Completions client preserving logical model names (`auto:bankihub-chat`) and sending `reasoning_effort=low`.

## Local Development (with `uv`)

```bash
cp .env.example .env
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run uvicorn app.main:app --reload --port 8002
```

Run tests & linter:
```bash
uv run pytest
uv run ruff check app tests
```

## Connecting to Laravel `api` (Zero-Downtime Feature Flag)

In `api/.env`:
```env
AI_SERVICE_URL=http://host.docker.internal:8002   # or http://127.0.0.1:8002 on Contabo
AI_INTERNAL_TOKEN=same-secret-as-INTERNAL_TOKEN
```
Leave `AI_SERVICE_URL=` empty at any time to roll back instantly to the in-process PHP agent.
