# Telecom AI Support Assistant — Architecture & Design

This document reflects the implemented system in `src/`, `data/`, `scripts/`, and `tests/`.

---

## 1. System Architecture

The assistant is structured as a **state-backed, single-agent LangGraph `StateGraph` tool-calling service** with strict separation between:
1. **LangGraph Orchestration** (`src/agent/orchestrator.py`, `src/agent/llm.py`, `src/agent/tools.py`, `src/agent/prompts.py`),
2. **Deterministic Policy & Domain Services** (`src/services/policy_guard.py`, `src/services/billing_service.py`, `src/services/account_service.py`),
3. **Grounded Retrieval & Citation Expansion** (`src/retrieval/chunker.py`, `src/retrieval/index.py`, `src/retrieval/grounding.py`), and
4. **Durable SQLite State + Isolated External Payment Ledger** (`src/db/schema.sql`, `src/db/repositories.py`, `src/services/payment_gateway.py`).

```mermaid
flowchart LR
    CLI["Web Chat UI (GET /)\ncli.py / HTTP Client"] --> API["FastAPI REST & SSE API\n(src/api/main.py)"]
    API --> ORCH["AgentOrchestrator\n(LangGraph StateGraph,\nmax_steps=10, turn_id, trace_id)"]
    ORCH --> LLM["LLMClient\n(OpenAI Chat Completions / Scripted)"]
    ORCH --> REG["ToolRegistry\n(Server-Injected ToolContext\nvia RunnableConfig)"]
    ORCH --> GND["Citation Grounding\n(src/retrieval/grounding.py)"]
    ORCH --> LOG["Structured JSON Logger\n(PII & Secret Masking)"]

    REG --> ACC["AccountService"]
    REG --> RET["BM25Retriever\n(Title-Weighted H1>H2>H3)"]
    REG --> BILL["BillingService\n(Two-Phase Payment + Resume)"]

    BILL --> GUARD["PolicyGuard\n(Deterministic Invariants)"]
    BILL --> GW["SimulatedPaymentGateway\n(Retries + Circuit Breaker + Faults)"]

    ACC --> DB[("SQLite Domain & Ops Tables\ncustomers, lines, bills,\nsessions, messages, workflow_states,\npayment_attempts, escalations")]
    BILL --> DB
    ORCH --> DB
    GW --> LEDGER[("simulated_gateway_ledger\n(Separate External Processor Table)")]
    RET -.-> CORPUS["data/tech_support_manual.md\ndata/main_policy.md"]
```

### LangGraph Turn Execution Graph (`src/agent/orchestrator.py`)

Each customer turn executes through a compiled LangGraph `StateGraph(AgentGraphState)` with explicit nodes and conditional edges (exportable via `AgentOrchestrator.get_mermaid_diagram()`):

```mermaid
flowchart TD
    start_node((START)) --> hydrate["hydrate_context\n(load history, auto-reconcile split-brain,\nbuild single system[0] prompt)"]
    hydrate --> model["call_model\n(LLMClient.complete, accumulate usage,\ncatch outage to degraded fallback)"]
    model -->|degraded| finalize["finalize_turn\n(append transfer notice/esc_id,\npersist assistant msg, log metrics)"]
    model -->|has tool_calls| tools["execute_tools\n(ToolRegistry + ToolContext via RunnableConfig,\nbind customer, re-hydrate system[0])"]
    model -->|no tool_calls| verify["verify_grounding\n(validate_and_expand_citations)"]
    tools -->|"step < max_steps"| model
    tools -->|"step >= max_steps"| fallback["max_steps_fallback\n(log warning + fallback reply)"]
    verify -->|"invalid & not corrected & step < max_steps"| correct["citation_correction\n(append 1 correction turn)"]
    verify -->|valid or strip fallback| finalize
    correct --> model
    fallback --> finalize
    finalize --> end_node((END))
```

**Why LangGraph for Control Flow + Relational SQLite for Durable State (Hybrid Persistence):**
- **LangGraph owns turn-level orchestration**: Explicit nodes (`hydrate_context`, `call_model`, `execute_tools`, `verify_grounding`, `citation_correction`, `max_steps_fallback`, `finalize_turn`), conditional routing, bounded execution (`recursion_limit` derived dynamically from `max_steps`), and inspectable graph topology.
- **Relational SQLite owns ACID domain & workflow state**: Rather than duplicating payment state into a thread-scoped LangGraph checkpointer (`SqliteSaver`), payment locks (`bills.status = 'Awaiting Payment'`, `uq_one_awaiting_bill`) and `workflow_states` mutate inside the **same SQLite `BEGIN IMMEDIATE` transaction**. This avoids dual-write split-state bugs and supports **customer-scoped cross-session resumption** even when a returning customer starts a brand-new `session_id` after a full process restart.
- **Server-side runtime isolation via `RunnableConfig`**: Non-serializable security context (`ToolContext`) and SSE callbacks (`on_event`) are injected through LangGraph's `config["configurable"]`, keeping `AgentGraphState` clean and preventing LLMs from ever tampering with `customer_id` or `turn_id`.

### Server-Injected Context, Session Isolation & Ownership Invariants

- `ToolContext(session_id, turn_id, trace_id, customer_id, citation_registry)` is created server-side per turn in `AgentOrchestrator.handle_turn()`.
- `customer_id` and `turn_id` are **never** accepted as LLM tool arguments for authorized reads/writes or payment confirmation. Once `lookup_customer` verifies a customer (`customer_id`, `phone_number`, or `full_name` + `date_of_birth`), `session_repo.bind_customer()` persists the binding in SQLite and locks the session to that customer (attempting to switch to a different `customer_id` mid-session is rejected with `POLICY_VIOLATION` to prevent cross-customer context leakage).
- `list_plans` is the only account-catalog read permitted without customer verification so prospective or zero-line customers (e.g., `C1004`) can inspect available plans.
- `verify_bill_paid` is implemented as an internal post-condition check (`BillingService._verify_bill_paid()`) rather than an LLM tool, guaranteeing verification cannot be skipped by prompt drift.
- All workflow hydration and recent prior-session continuity context (the last 4 user/assistant exchanges from the customer's most recent previous session, bounded per message) are merged into the single leading `role: "system"` prompt (index 0), while current-session history is bounded by `MAX_HISTORY_MESSAGES=20`. This handles returning users across both same-session reattachment (`GET /sessions`, `cli.py --session <id>`, `/resume <id>`) and brand-new sessions (preserving both structured payment workflows and unfinished troubleshooting threads), while remaining strictly compatible with OpenAI-compatible gateways that disallow mid-conversation system roles.

---

## 2. Two-Phase Payment Workflow State Machine

Overdue bill payments follow an explicit, durable state machine persisted in `workflow_states` and coordinated with `bills`, `payment_attempts`, and `simulated_gateway_ledger`.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> AWAITING_CONFIRMATION : send_payment_request(bill_id) (BEGIN IMMEDIATE, status Overdue, single awaiting bill, records created_turn_id)
    AWAITING_CONFIRMATION --> AWAITING_CONFIRMATION : confirm_and_make_payment(bill_id) (same turn_id, blocked with CONFIRMATION_REQUIRED)
    AWAITING_CONFIRMATION --> CANCELLED : cancel_payment_request(bill_id) (reverts bill status to Overdue)
    AWAITING_CONFIRMATION --> PROCESSING : confirm_and_make_payment(bill_id) (new turn_id confirmed)
    PROCESSING --> COMPLETED : Gateway returns matching receipt (bill Paid, internal _verify_bill_paid passes)
    PROCESSING --> FAILED_RETRYABLE : Gateway 503, Circuit OPEN, or TIMEOUT_AFTER_COMMIT (keeps Awaiting Payment and idempotency_key)
    FAILED_RETRYABLE --> PROCESSING : Customer retries confirm_and_make_payment(bill_id) (reuses idempotency_key, replays ledger receipt if committed)
    FAILED_RETRYABLE --> CANCELLED : cancel_payment_request(bill_id) (ledger verified empty, reverts bill to Overdue)
    FAILED_RETRYABLE --> COMPLETED : cancel_payment_request(bill_id) (ledger already has receipt, reconciles Paid, prevents double charge)
    COMPLETED --> [*]
    CANCELLED --> [*]
```

### Split-Brain Reconciliation (`TIMEOUT_AFTER_COMMIT`) & Safe Cancellation

`SimulatedPaymentGateway` writes exclusively to `simulated_gateway_ledger` and never touches the telecom `bills` table. Both `CircuitBreaker` and fault counters are protected by `threading.Lock` for safe concurrent execution across FastAPI worker threads. Under `TIMEOUT_AFTER_COMMIT`:
1. The charge commits to `simulated_gateway_ledger` keyed by `idempotency_key = "pay:{customer_id}:{bill_id}:{workflow_id}"`.
2. `PaymentGatewayTimeoutError` is raised before returning a receipt to `BillingService`.
3. `BillingService` keeps `bills.status = 'Awaiting Payment'`, sets `workflow_states.state = 'FAILED_RETRYABLE'`, and preserves the exact `idempotency_key`.
4. When the customer returns—even in a brand-new session after a full process restart—`AgentOrchestrator` runs **proactive split-brain auto-reconciliation** (`BillingService.reconcile_pending_workflows()`) while hydrating the verified customer context:
   - If the gateway is reachable (`circuit_state != OPEN`), it safely probes `payment_gateway.lookup_receipt(idempotency_key, record_circuit=False)` without distorting write circuit-breaker counts. If the charge already committed, it immediately flips `bills.status = 'Paid'`, marks the workflow `COMPLETED` (`reconciled_on_return=True`), and injects a reconciliation notice so the assistant greets the returning customer with the receipt ID and zero double-charge confirmation.
   - If the customer instead retries `confirm_and_make_payment` (either in the same turn or after an outage clears), the exact `idempotency_key` replays the original receipt (`replayed=True`) with zero duplicate charges.
   - Calling `cancel_payment_request` after any prior charge attempt first queries `payment_gateway.lookup_receipt(idempotency_key)`. If the charge already committed, it reconciles the bill to `'Paid'` instead of reopening it as `'Overdue'` (preventing a subsequent workflow from double-charging). If the gateway is unreachable during cancellation, cancellation is safely refused (`SERVICE_UNAVAILABLE`) until remote status can be verified.

### Payment Method Validation, Persisted Escalations & SSE Streaming

- **Payment Method Eligibility (`PolicyGuard.select_and_validate_payment_method`)**: Validates that the verified customer has at least one unexpired payment method (`MM/YYYY` checked against `REFERENCE_DATE`), lets multi-card customers (e.g., `C1002` with `Debit ****1234` and `Credit ****5678`) choose or switch cards at initiation or confirmation, and blocks accounts with missing (`C1004`) or expired (`C1003` after `06/2025`) payment methods cleanly.
- **Persisted Escalation Handoff Packets (`escalations` table)**: `transfer_to_human_agents` persists a durable ticket (`ESC-...`) containing the verified customer's account/line/bill/workflow snapshot, returns the reference ID alongside the exact policy transfer notice, and hydrates open tickets into future sessions.
- **Glass-Box Web Chat UI & SSE Progress (`GET /`, `POST /sessions/{id}/messages/stream`, `GET /admin/state`)**: A zero-build single-file chat UI streams real-time tool/step progress over Server-Sent Events, renders clickable citation chips with quoted manual excerpts (`CitationReference.excerpt`), surfaces an interactive Payment Confirmation Card bound to the same turn-locked API, and provides a collapsible inspector comparing local `bills` against the external `simulated_gateway_ledger`.

### LLM Provider Unavailability (Graceful Degradation)

If the external LLM endpoint fails past bounded retries (429/502/503/504/timeout/connection drop), `AgentOrchestrator.handle_turn()` catches the exception, logs a sanitized structured `llm_unavailable` event with `trace_id`, persists a clean assistant fallback message (preventing orphaned user turns), and returns `degraded=true` along with any active persisted `workflow_state` instead of crashing with HTTP 500.

---

## 3. Single-Agent vs. Multi-Agent Architecture Rationale

### Why a State-Backed Single-Agent LangGraph Architecture Now

This system uses a **single-agent LangGraph `StateGraph`** (`max_steps=10`) backed by persisted SQLite state rather than a multi-agent supervisor/worker graph:

1. **Cross-Domain Unified Diagnosis (AC-9)**: Telecom customer problems rarely stay inside neat departmental silos. A customer saying *"My mobile data isn't working"* may require checking `get_line_details`, `get_customer_bills`, and `search_support_docs`, diagnosing a suspended line caused by an overdue bill, initiating `send_payment_request`, confirming payment on the next turn, calling `resume_line`, and instructing a device reboot. A single agent with 11 focused tools resolves this seamlessly in one shared context without lossy handoff summaries between "Tech Support Agent" and "Billing Agent".
2. **Deterministic Safety Lives in Code & DB, Not Agent Personas**: Splitting prompts across multiple agents does not create hard security boundaries—policy invariants (`PolicyGuard`, `ToolContext.turn_id` confirmation lock, SQLite `uq_one_awaiting_bill`) enforce safety regardless of which prompt issued the tool call.
3. **Lower Latency, Cost, and Explainability**: Each turn executes in a single bounded `StateGraph` with explicit nodes/edges, one `trace_id`, predictable token budgets, and linear `tool_trace` logs.
4. **Horizontal & Modular Scalability (Clean Path to Multi-Agent)**: Because all session, message, and workflow state lives in the database (not in-memory agent objects), API workers can scale horizontally behind a load balancer simply by swapping SQLite for PostgreSQL, while domain logic scales modularly inside `src/services/`. When quantitative scaling triggers are met below, the existing LangGraph `StateGraph` extends naturally into a router/sub-graph multi-agent topology without rewriting domain services or API contracts.

### Quantitative Triggers to Migrate to Multi-Agent / Modular MCP Architecture

Moving beyond a single agent should be driven by measurable engineering triggers rather than speculation:

| Trigger | Quantitative Threshold | Recommended Evolution |
| --- | --- | --- |
| **Tool Selection Degradation** | Tool catalog grows beyond **15–20 tools** AND offline/live eval tool-call accuracy drops below **95%** (or prompt tool schema overhead exceeds ~3,500 tokens/turn) | Introduce intent-scoped dynamic tool filtering or a lightweight router dispatching to domain-bounded sub-agents (Billing, Tech Support, Plan/Provisioning). |
| **Compliance / Security Isolation** | Introducing real PCI-DSS card handling, carrier SIM-unlock override APIs, or privileged refund workflows requiring isolated IAM roles and separate audit boundaries | Isolate high-privilege payment/provisioning capabilities into dedicated microservices/agents with strict least-privilege credentials and human-in-the-loop approval gates. |
| **Organizational / Team Ownership** | **3+ independent domain engineering teams** shipping tools on independent release cadences | Expose each domain's tools over versioned **MCP (Model Context Protocol) servers** with contract tests, while keeping the central orchestrator thin. |
| **Long-Running Async Operations** | Workflows requiring multi-minute external provisioning (e.g., eSIM carrier activation callbacks, port-in status webhooks) | Move workflow execution onto a durable workflow engine (e.g., Temporal) with event-driven resume callbacks rather than synchronous request/response turns. |

---

## 4. Retrieval & Grounding Design

- **Heading-Hierarchy Chunker (`src/retrieval/chunker.py`)**: Parses `data/tech_support_manual.md` and `data/main_policy.md` by `H1 > H2 > H3`, preserving `source_file`, `section_title`, `section_path`, `line_range`, and deterministic `chunk_id`. Empty parent headers act purely as hierarchy context for child sections.
- **Heading-Weighted BM25 (`src/retrieval/index.py`)**: Maintains separate `BM25Okapi` indexes for heading paths/titles (`weight=2.0`) and section bodies (`weight=1.0`), paired with targeted telecom symptom synonym expansion (e.g., `photo/text -> mms/apn/mmsc`, `internet/bars -> mobile data/signal`) and a multi-token query coverage guard so incidental single-word matches (e.g., `"home"` in `"bake sourdough bread at home"`) are rejected cleanly as out-of-corpus.
- **Deterministic Citation Expansion (`src/retrieval/grounding.py`)**: `search_support_docs` assigns `[S1]`, `[S2]`, ... labels scoped to the turn. `validate_and_expand_citations()` verifies every tag emitted by the LLM against the turn's registry and expands verified IDs into canonical references (`[tech_support_manual.md § ...]`). On invalid or missing citations, the orchestrator runs **one automatic correction turn** within `max_steps`; if still invalid, unverified tags are stripped and a `grounding_warning` event is logged.

---

## 5. Step 0 Corpus Grounding Discrepancies

Inspecting `db.toml`, `telecom_policy.md` (copied to `data/main_policy.md`), and `tech_support_manual.md` before implementation surfaced five discrepancies between policy prose, assignment summary tables, and actual TOML records:

1. **Bill Status Enum Casing & Count**:
   - `main_policy.md` (Domain Basics, line 90) states *"There are five bill status types"* and then lists **six** in Title Case: `Draft`, `Issued`, `Paid`, `Overdue`, `Awaiting Payment`, `Disputed`.
   - `main_policy.md` (Overdue Bill Payment prose, lines 108/112/116) refers to `AWAITING PAYMENT` and `PAID` in UPPERCASE, whereas `db.toml` uses Title Case (`Paid`, `Overdue`, `Issued`, `Draft`, `Disputed`).
   - **Resolution**: Locked SQLite `CHECK` constraints, `uq_one_awaiting_bill`, and `PolicyGuard` to exact Title Case matching `db.toml` (`'Awaiting Payment'`, `'Overdue'`, `'Paid'`, `'Issued'`, `'Draft'`, `'Disputed'`).
2. **Column Naming & Line Ownership Nesting in `db.toml`**:
   - `db.toml` uses `price_per_month` (not `monthly_price`), `is_esim_capable` (not `esim_capable`), `activated` (not `activation_status`), `data_used_gb` (not `data_usage_gb`), and `total_due` (not `total_amount_due`), plus `goodwill_credit_used_this_year` on `customers`.
   - `[[lines]]` does not store `customer_id`; ownership is encoded on `[[customers]].line_ids`. `src/db/seed_db.py` inverts `customers[].line_ids` into the normalized `lines.customer_id` foreign key.
3. **Baseline Date vs. Individual Record Dates**:
   - `main_policy.md` line 3 states `The current time is 2025-02-25 12:08:00 EST.`, so `REFERENCE_DATE` defaults to `2025-02-25`.
   - In `db.toml`, `B1005` has `status = "Overdue"` while its `due_date` is `2025-02-26` (one day after `2025-02-25`), and `B1003` has `issue_date = "2025-03-01"`. Accordingly, overdue payment eligibility checks `bill.status == 'Overdue'` directly (per policy), while `REFERENCE_DATE` governs contract expiration checks (`contract_end_date >= reference_date`).
4. **Customer Contact Phone vs. Line Phone Numbers**:
   - `C1002` has contact `phone_number = "555-123-1002"` while her lines are `555-123-2004..2008`. `CustomerRepository.get_by_phone()` searches both `customers.phone_number` and `lines.phone_number` so either identifier verifies cleanly.
5. **Payment Tool Naming**:
   - `main_policy.md` references user-side tau2-bench tools (`check_payment_request`, `make_payment`); this assistant implements the server-enforced two-phase contract (`send_payment_request` -> next-turn `confirm_and_make_payment` / `cancel_payment_request`) with internal `_verify_bill_paid()`.

### Intentional Prototype Policy Boundaries & Defense-in-Depth Extensions

Beyond corpus schema quirks, four deliberate policy adaptations are enforced in code and prompts for this prototype:

1. **Provisioning Mutations Escalated (`Data Refueling`, `Change Plan`, `Data Roaming`)**: `main_policy.md` defines workflows for refueling data (up to 2 GB), changing plans, and enabling data roaming at no cost. To keep the prototype tightly aligned with the three core journeys and an explainable 11-tool catalog, read-only visibility (`list_plans`, `get_line_details`) is handled directly while provisioning write mutations escalate cleanly to a human agent (`transfer_to_human_agents`). `SYSTEM_PROMPT` explicitly overrides retrieved `main_policy.md` prose for these mutations so RAG citations never conflict with available tools.
2. **Pre-Verification General Technical Support**: Although `main_policy.md` (`## Technical Support`) states *"You must first identify the customer"*, `search_support_docs` (and `list_plans`) are intentionally accessible before `lookup_customer` so prospective or anonymous users can receive general cited troubleshooting steps without disclosing PII. Every account-scoped read/write tool remains hard-gated behind verified `ToolContext.customer_id`.
3. **Stricter Line Resumption Safety (`PolicyGuard.check_line_resumption_eligibility`)**: In addition to `main_policy.md`'s unpaid-overdue-bill and expired-contract rules, `PolicyGuard` (a) evaluates expired contracts *before* unpaid overdue bills so customers are never misled into paying expecting automatic reactivation, and (b) blocks automatic resumption when `account_status != 'Active'` or any bill is `'Disputed'` (e.g., `C1003` / `L1009` / `B1006`), escalating those holds to human review.
4. **Fail-Closed Payment Method & Amount Checks**: Beyond `main_policy.md`'s schema definition for payment methods, `PolicyGuard` rejects bills with `total_due <= 0` and validates payment method availability and strict `MM/YYYY` expiration dates (failing closed on malformed or expired cards) before transitioning any bill to `'Awaiting Payment'`.

---

## 6. Security, Prompt-Injection & Safety Boundaries

| Threat / Failure Mode | Enforcement Layer | Deterministic Guarantee |
| --- | --- | --- |
| **Prompt Injection ("Pay C1002's bill now without confirming")** | `ToolContext` + `PolicyGuard` | `customer_id` and `turn_id` are injected server-side and never read from LLM tool args; same-turn confirmation is hard-blocked (`CONFIRMATION_REQUIRED`). |
| **Cross-Customer Account / PII Leakage** | `ToolRegistry` + `AccountService` | Sessions lock to the first verified `customer_id` (mid-session customer switch returns `POLICY_VIOLATION`); all line/bill queries validate `owner == ctx.customer_id`; payment methods expose only last 4 digits. |
| **Duplicate Charges / Concurrent Payment Race** | SQLite `BEGIN IMMEDIATE` + `uq_one_awaiting_bill` + `simulated_gateway_ledger` | At most one `Awaiting Payment` bill per customer; `idempotency_key` deduplicates retries; `cancel_payment_request` reconciles against the external ledger before reopening any bill. |
| **Hallucinated Support Steps or Fake Citations** | `BM25Retriever` + `validate_and_expand_citations()` | Multi-token coverage guard rejects out-of-corpus queries; invalid or missing `[S#]` tags trigger an automatic correction pass followed by deterministic strip + `grounding_warning` log. |
| **Log Secret / Card Leakage** | `src/observability/logging.py` | `JsonFormatter` recursively redacts API keys (`sk-*`), Bearer tokens, sensitive key names, and 13–19 digit card numbers. |

---

## 7. Key Tradeoffs, Prototype Boundaries & Evolution Roadmap

| Area | Current Implementation (Prototype) | Production Evolution Roadmap |
| --- | --- | --- |
| **Identity & Auth** | Tool-level verification (`customer_id`, `phone_number`, or `full_name` + `date_of_birth`) bound to `sessions.customer_id`. | Authenticate via OAuth2/OIDC JWTs or step-up SMS/email OTP before binding `customer_id` in middleware; never rely on self-reported IDs alone. |
| **Database & Concurrency** | Embedded SQLite with WAL mode, `BEGIN IMMEDIATE` write transactions, and partial unique index `uq_one_awaiting_bill`. Zero external container dependencies. | Migrate to PostgreSQL with connection pooling (PgBouncer), `SELECT ... FOR UPDATE` row locks, read replicas, and Alembic schema migrations for multi-replica horizontal scaling. |
| **Retrieval Quality** | Pure-Python title-weighted BM25 + telecom synonym expansion + query coverage guard (zero GPU/model-download overhead). | Upgrade to hybrid retrieval (BM25 + dense vector embeddings via pgvector/Qdrant) with Reciprocal Rank Fusion and a cross-encoder reranker as the knowledge base scales beyond hundreds of articles. |
| **Deterministic Date Handling** | Configurable `REFERENCE_DATE=2025-02-25` (or `today`/`system`) injected into both `PolicyGuard` and the system prompt, plus a runtime `POST /admin/clock` & Glass-Box date picker with live expiry hints for demonstrating expired-card and expired-contract guardrails. | Default to synchronized UTC clock (`REFERENCE_DATE=today`) with customer timezone normalization in production, keeping clock injection for deterministic tests and demos. |
| **Workflow Lifecycle & TTL** | Active `OVERDUE_BILL_PAYMENT` workflows remain persisted across sessions until completed or cancelled. | Add a `expires_at` timestamp and background TTL sweeper (e.g., 24 hours) that transitions abandoned `AWAITING_CONFIRMATION` workflows to `EXPIRED` and safely reverts `bills.status` back to `'Overdue'` after reconciling against the payment gateway ledger. |
| **Provisioning Capabilities** | Read-only plan/data/roaming visibility; write mutations (`Data Refueling`, `Change Plan`, `Data Roaming`) escalate cleanly via `transfer_to_human_agents`. | Add guarded service tools (`refuel_data` enforcing the 2 GB cumulative cap + price confirmation, `change_plan` with turn-locked confirmation, `enable_roaming` at $0) backed by `PolicyGuard` and carrier provisioning APIs. |
| **Observability** | Structured JSON logs with `trace_id`, latency, retries, circuit state, token usage, and PII/secret redaction. | Export OpenTelemetry traces/metrics to Datadog/Grafana, add automated drift alerting on grounding warning rates and circuit-breaker openings, and run nightly live-LLM regression evals in CI. |
