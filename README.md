# Telecom AI Support Assistant

A state-backed telecom AI support assistant built with FastAPI, SQLite, pure-Python weighted BM25 retrieval, deterministic code/DB policy guardrails, and an OpenAI-compatible single-agent **LangGraph `StateGraph`** orchestrator.

## Core Capabilities

- **Account Inquiries (Journey 1)**: Forgiving identity verification (`customer_id`, `phone_number` including US `+1` prefixes, or `full_name` + `date_of_birth` in ISO or natural date formats), session-locked customer ownership checks, public plan catalog queries (`list_plans`), masked payment methods, and composite account/line/device/bill queries.
- **Grounded Troubleshooting & Unified Account Awareness (Journey 2)**: Heading-hierarchy Markdown chunking (`H1 > H2 > H3`), title-weighted BM25 retrieval over `data/tech_support_manual.md` and `data/main_policy.md`, deterministic `[S1]` citation validation & canonical expansion with quoted `excerpt` previews, plain-English translation of device troubleshooting steps, automatic correction/strip fallback, out-of-corpus refusal, and account-aware diagnosis bridging suspended lines to billing recovery.
- **Two-Phase Overdue Bill Payment & Fault Tolerance (Journey 3)**: Code + SQLite (`uq_one_awaiting_bill` + `BEGIN IMMEDIATE`) policy enforcement, payment method validation & card selection/expiry checks (`MM/YYYY` vs. `REFERENCE_DATE`), server-generated `turn_id` confirmation lock, separate external `simulated_gateway_ledger`, bounded retries with exponential backoff + jitter, 3-state circuit breaker (`CLOSED` / `OPEN` / `HALF_OPEN`), cross-session workflow hydration, **proactive split-brain auto-reconciliation on return** (`TIMEOUT_AFTER_COMMIT`), and persisted human escalation tickets (`ESC-...`).
- **Interactive Web Chat UI & Glass-Box Inspector**: Zero-build single-file chat interface served at `GET /` with real-time SSE progress streaming (`POST /sessions/{id}/messages/stream`), clickable citation excerpt chips, interactive Payment Confirmation Card, live tool-trace waterfall, side-by-side local `bills` vs. external `simulated_gateway_ledger` split-brain monitor, and 1-click fault injection.

---

## Quickstart (< 2 Minutes)

### Option A: Using `uv` (Recommended)

```bash
make setup          # Creates .venv (Python 3.12) and installs dependencies
make test           # Runs all 54 unit + integration tests (AC-1 through AC-9, LangGraph & edge cases)
make demo           # Runs end-to-end scenarios (journeys, resume, outage recovery)
make reset          # Wipes SQLite DB and re-seeds fresh data from data/db.toml
```

### Option B: Standard `pip` (Python 3.11+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

### Configure LLM & Run the App

1. **Create `.env`**:
   - **With the provided live API key** (one-time link: https://1time.io/v/#Jgi0nXXhE5CLR03tOc_UQaPe — or use your own OpenAI-compatible key): create `.env` with `cp .env.example .env`, then set `LLM_MODE=openai` and paste the provided key/settings:

   ```dotenv
   # Standard OpenAI
   LLM_MODE=openai
   LLM_API_KEY=<your-api-key>
   LLM_MODEL=gpt-4o-mini

   # Or OpenRouter / any OpenAI-compatible gateway:
   # LLM_MODE=openai
   # LLM_BASE_URL=https://openrouter.ai/api/v1
   # LLM_API_KEY=<your-api-key>
   # LLM_MODEL=<provider/model-id>
   # LLM_TIMEOUT_SECONDS=60
   ```

   > **Note:** Leaving `LLM_MODE=mock` (the default in `.env.example`) runs the app in deterministic offline mode even if an API key is present. If you received a ready-to-use `.env` snippet, you can paste it directly into `.env`.

   - **Offline / zero-key exploration**: simply run `cp .env.example .env` and keep `LLM_MODE=mock`.

2. **Start the FastAPI server** (automatically runs idempotent DB seeding from `data/db.toml` and builds the BM25 index on startup):

```bash
make run
# Without uv (activated .venv):
# uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload

# Web Chat UI + Glass-Box Inspector: http://127.0.0.1:8000/
# OpenAPI Docs:                      http://127.0.0.1:8000/docs
# Health / active LLM mode check:    http://127.0.0.1:8000/health
```

> Confirm live LLM mode is active via the **`LLM: openai`** pill in the Web UI header (or `"llm_mode": "openai"` at `/health`).

3. **Explore in the Web UI** (`http://127.0.0.1:8000/`) using the built-in quick scenarios, or test directly with seeded accounts:
   - `C1002` (Sarah Johnson, DOB `1990-11-22`): overdue bill `B1005` ($425.00) & suspended line `L1004` (two-phase payment + unified troubleshooting).
   - `C1001` (John Smith): name-only verification guardrail & prompt-injection isolation test.
   - `C1003` (disputed bill & suspended line `L1009`): policy hard-block + persisted `ESC-...` escalation ticket.

4. **(Optional) Launch the interactive CLI client** in another terminal (supports `/sessions`, `/resume <session_id>`, `/history`, `/new`, `/reset`, or `--session <session_id>` to reopen an earlier session):

```bash
make cli
# Without uv (activated .venv): python cli.py
# Or reattach directly to a previous session:
uv run python cli.py --session <session_id>
```

---

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_MODE` | `mock` | `"openai"` for live OpenAI-compatible Chat Completions; `"mock"` for deterministic offline mode |
| `LLM_BASE_URL` | `None` (falls back to `OPENAI_BASE_URL`) | Optional OpenAI-compatible base URL ending in `/v1` |
| `LLM_API_KEY` | `None` (falls back to `OPENAI_API_KEY`) | API key (`"local"` accepted for local gateways) |
| `LLM_MODEL` | `gpt-4o-mini` | Model identifier string |
| `LLM_TIMEOUT_SECONDS` | `30` | HTTP timeout for LLM completions |
| `REFERENCE_DATE` | `2025-02-25` | Corpus baseline date grounded in `data/main_policy.md` (`YYYY-MM-DD`, or `today`/`system` to track live wall-clock date) |
| `DB_PATH` | `./telecom_support.db` | SQLite database file path |
| `DATA_DIR` | `./data` | Directory containing `db.toml`, `main_policy.md`, `tech_support_manual.md` |
| `PAYMENT_FAULT_MODE` | `NONE` | Simulated gateway fault mode: `NONE`, `TRANSIENT_503`, `HARD_OUTAGE`, `TIMEOUT_AFTER_COMMIT` |
| `PAYMENT_TRANSIENT_FAILURES` | `2` | Number of 503 failures before success in `TRANSIENT_503` mode |
| `PAYMENT_RETRY_MAX_ATTEMPTS` | `3` | Max gateway charge attempts per confirmation |
| `PAYMENT_RETRY_BASE_DELAY_SECONDS` | `0.05` | Base backoff delay (exponential + jitter) between gateway retries |
| `PAYMENT_CIRCUIT_FAILURE_THRESHOLD` | `3` | Consecutive failures required to open the circuit breaker |
| `PAYMENT_CIRCUIT_COOLDOWN_SECONDS` | `30.0` | Cooldown before transitioning `OPEN -> HALF_OPEN` |
| `MAX_AGENT_STEPS` | `10` | Maximum tool/reasoning iterations per turn |
| `MAX_HISTORY_MESSAGES` | `20` | Sliding window of prior user/assistant messages sent to the LLM |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Target server URL used by `cli.py` |

---

## REST API Endpoints

| Method & Path | Description |
| --- | --- |
| `GET /` | Minimal zero-build Web Chat UI with clickable citation chips, Payment Confirmation Card, SSE progress, and collapsible Glass-Box Inspector |
| `POST /sessions` | Create a new conversation session |
| `GET /sessions` | List recent persisted sessions (optional `?customer_id=&limit=`), with message counts & active workflow badges |
| `POST /sessions/{session_id}/messages` | Process a customer turn; returns `{reply, customer_id, citations, workflow_state, tool_trace, trace_id, usage, degraded, reconciled_payments, escalation_id}` |
| `POST /sessions/{session_id}/messages/stream` | Process a customer turn and stream real-time SSE progress events (`turn_started`, `step_status`, `tool_started`, `tool_completed`, `reconciled_on_return`, `turn_completed`) |
| `GET /sessions/{session_id}` | Inspect persisted message history, bound `customer_id`, `active_workflows`, and `open_escalations` |
| `GET /admin/state` | Read-only Glass-Box inspector snapshot: active clock & expiry summary, local `bills`, external `simulated_gateway_ledger`, active workflows, escalations, circuit state & fault mode |
| `POST /admin/clock` | Switch runtime reference date (`YYYY-MM-DD` or `today`/`system`) for live expiry demos; returns expired contracts & payment methods for that date |
| `POST /admin/faults` | Configure simulated payment gateway fault mode (`NONE`, `TRANSIENT_503`, `HARD_OUTAGE`, `TIMEOUT_AFTER_COMMIT`) |
| `POST /admin/reset` | Atomically wipe sessions/workflows/ledger/escalations, re-seed from `data/db.toml`, and reset faults, circuit breaker & clock to baseline for a fresh demo |
| `GET /health` | Report DB connectivity, BM25 chunk count, `reference_date`, `clock_mode`, `llm_mode`, circuit-breaker state, and fault mode |

---

## Testing, Demo, Evaluation & Docker

```bash
# Run full unit + AC-1..AC-9 integration test suite
make test

# Run repeatable end-to-end scenario walkthrough
make demo

# Run offline evaluation smoke suite (writes to a temp report without overwriting evals/sample_results.md)
uv run python scripts/run_evals.py --mode mock --output /tmp/eval_mock.md

# Run live-LLM evaluation (reads .env automatically, or pass overrides inline)
make eval
# Or inline without .env:
# LLM_MODE=openai LLM_API_KEY=<your-key> LLM_MODEL=gpt-4o-mini make eval

# Build and run with Docker
docker build -t telecom-ai-assistant .
# Using your .env file (recommended — supports OpenAI, OpenRouter, or custom base URLs):
docker run --rm -p 8000:8000 --env-file .env telecom-ai-assistant
# Or inline for OpenAI:
# docker run --rm -p 8000:8000 -e LLM_MODE=openai -e LLM_API_KEY=<your-key> telecom-ai-assistant
```

See [DESIGN.md](DESIGN.md) for system architecture diagrams, state machine specifications, single-agent vs. multi-agent tradeoff analysis, Step 0 corpus grounding findings, and evolution roadmap.
