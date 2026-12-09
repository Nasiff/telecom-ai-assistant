-- Telecom AI Support Assistant SQLite Schema
-- Enum string casings are locked directly to data/db.toml (Title Case for domain statuses).

PRAGMA foreign_keys = ON;

-- =============================================================================
-- Seeded Domain Tables (from data/db.toml)
-- =============================================================================

CREATE TABLE IF NOT EXISTS plans (
    plan_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    data_limit_gb REAL NOT NULL,
    price_per_month REAL NOT NULL,
    data_refueling_price_per_gb REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS devices (
    device_id TEXT PRIMARY KEY,
    device_type TEXT NOT NULL,
    model TEXT NOT NULL,
    imei TEXT,
    is_esim_capable INTEGER NOT NULL,
    activated INTEGER NOT NULL,
    activation_date TEXT,
    last_esim_transfer_date TEXT
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    date_of_birth TEXT NOT NULL,
    email TEXT NOT NULL,
    phone_number TEXT NOT NULL,
    address_json TEXT NOT NULL,
    account_status TEXT NOT NULL CHECK (
        account_status IN ('Active', 'Suspended', 'Pending Verification', 'Closed')
    ),
    created_at TEXT NOT NULL,
    payment_methods_json TEXT NOT NULL,
    last_extension_date TEXT,
    goodwill_credit_used_this_year REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS lines (
    line_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    phone_number TEXT NOT NULL,
    plan_id TEXT NOT NULL REFERENCES plans(plan_id),
    device_id TEXT REFERENCES devices(device_id),
    status TEXT NOT NULL CHECK (
        status IN ('Active', 'Suspended', 'Pending Activation', 'Closed')
    ),
    data_used_gb REAL NOT NULL DEFAULT 0.0,
    data_refueling_gb REAL NOT NULL DEFAULT 0.0,
    roaming_enabled INTEGER NOT NULL DEFAULT 0,
    contract_end_date TEXT NOT NULL,
    last_plan_change_date TEXT,
    last_sim_replacement_date TEXT,
    suspension_start_date TEXT
);

CREATE INDEX IF NOT EXISTS idx_lines_customer_id ON lines(customer_id);
CREATE INDEX IF NOT EXISTS idx_lines_phone_number ON lines(phone_number);

CREATE TABLE IF NOT EXISTS bills (
    bill_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    period_start TEXT NOT NULL,
    period_end TEXT NOT NULL,
    issue_date TEXT NOT NULL,
    due_date TEXT NOT NULL,
    total_due REAL NOT NULL,
    line_items_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('Draft', 'Issued', 'Paid', 'Overdue', 'Awaiting Payment', 'Disputed')
    )
);

CREATE INDEX IF NOT EXISTS idx_bills_customer_id ON bills(customer_id);

-- Database-level policy invariant: at most one 'Awaiting Payment' bill per customer.
CREATE UNIQUE INDEX IF NOT EXISTS uq_one_awaiting_bill
ON bills(customer_id)
WHERE status = 'Awaiting Payment';

-- =============================================================================
-- Operational Tables
-- =============================================================================

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    customer_id TEXT REFERENCES customers(customer_id),
    status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'CLOSED')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    turn_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    content TEXT NOT NULL,
    tool_calls_json TEXT,
    citations_json TEXT,
    trace_id TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id, created_at);

CREATE TABLE IF NOT EXISTS workflow_states (
    workflow_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    workflow_type TEXT NOT NULL CHECK (workflow_type IN ('OVERDUE_BILL_PAYMENT')),
    state TEXT NOT NULL CHECK (
        state IN (
            'AWAITING_CONFIRMATION',
            'PROCESSING',
            'FAILED_RETRYABLE',
            'COMPLETED',
            'CANCELLED'
        )
    ),
    created_turn_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_workflow_states_customer_state
ON workflow_states(customer_id, state);

CREATE TABLE IF NOT EXISTS payment_attempts (
    attempt_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    bill_id TEXT NOT NULL REFERENCES bills(bill_id),
    amount REAL NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('PROCESSING', 'SUCCEEDED', 'FAILED_TRANSIENT', 'FAILED_PERMANENT')
    ),
    gateway_receipt_id TEXT,
    error_code TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- =============================================================================
-- Simulated External Payment Processor Ledger (Separate from Local Bills Table)
-- =============================================================================

CREATE TABLE IF NOT EXISTS simulated_gateway_ledger (
    idempotency_key TEXT PRIMARY KEY,
    receipt_id TEXT NOT NULL UNIQUE,
    customer_id TEXT NOT NULL,
    bill_id TEXT NOT NULL,
    amount REAL NOT NULL,
    committed_at TEXT NOT NULL
);

-- =============================================================================
-- Persisted Human Escalation Tickets
-- =============================================================================

CREATE TABLE IF NOT EXISTS escalations (
    escalation_id TEXT PRIMARY KEY,
    customer_id TEXT REFERENCES customers(customer_id),
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    reason TEXT NOT NULL,
    summary_context TEXT NOT NULL,
    account_snapshot_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('OPEN', 'RESOLVED')),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_escalations_customer_status
ON escalations(customer_id, status);
