"""SQLite repositories for domain, operational, and simulated gateway ledger tables."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


# =============================================================================
# Typed Domain & Operational Records
# =============================================================================


class PaymentMethod(BaseModel):
    method_type: str
    account_number_last_4: str
    expiration_date: str


class Address(BaseModel):
    street: str = ""
    city: str = ""
    state: str = ""
    zip_code: str = ""


class CustomerRecord(BaseModel):
    customer_id: str
    full_name: str
    date_of_birth: str
    email: str
    phone_number: str
    address: Address
    account_status: str
    created_at: str
    payment_methods: list[PaymentMethod] = Field(default_factory=list)
    last_extension_date: str | None = None
    goodwill_credit_used_this_year: float = 0.0


class PlanRecord(BaseModel):
    plan_id: str
    name: str
    data_limit_gb: float
    price_per_month: float
    data_refueling_price_per_gb: float


class DeviceRecord(BaseModel):
    device_id: str
    device_type: str
    model: str
    imei: str | None = None
    is_esim_capable: bool
    activated: bool
    activation_date: str | None = None
    last_esim_transfer_date: str | None = None


class LineRecord(BaseModel):
    line_id: str
    customer_id: str
    phone_number: str
    plan_id: str
    device_id: str | None = None
    status: str
    data_used_gb: float
    data_refueling_gb: float
    roaming_enabled: bool
    contract_end_date: str
    last_plan_change_date: str | None = None
    last_sim_replacement_date: str | None = None
    suspension_start_date: str | None = None
    plan: PlanRecord | None = None
    device: DeviceRecord | None = None


class BillLineItem(BaseModel):
    description: str
    amount: float
    date: str
    item_type: str


class BillRecord(BaseModel):
    bill_id: str
    customer_id: str
    period_start: str
    period_end: str
    issue_date: str
    due_date: str
    total_due: float
    line_items: list[BillLineItem] = Field(default_factory=list)
    status: str


class SessionRecord(BaseModel):
    session_id: str
    customer_id: str | None = None
    status: str
    created_at: str
    updated_at: str


class MessageRecord(BaseModel):
    message_id: str
    session_id: str
    turn_id: str
    role: str
    content: str
    tool_calls: list[dict[str, Any]] | None = None
    citations: list[dict[str, Any]] | None = None
    trace_id: str | None = None
    created_at: str


class WorkflowStateRecord(BaseModel):
    workflow_id: str
    customer_id: str
    session_id: str
    workflow_type: str
    state: str
    created_turn_id: str
    payload: dict[str, Any] = Field(default_factory=dict)
    updated_at: str


class PaymentAttemptRecord(BaseModel):
    attempt_id: str
    idempotency_key: str
    customer_id: str
    bill_id: str
    amount: float
    status: str
    gateway_receipt_id: str | None = None
    error_code: str | None = None
    created_at: str
    updated_at: str


class GatewayLedgerEntry(BaseModel):
    idempotency_key: str
    receipt_id: str
    customer_id: str
    bill_id: str
    amount: float
    committed_at: str


class EscalationRecord(BaseModel):
    escalation_id: str
    customer_id: str | None = None
    session_id: str
    reason: str
    summary_context: str
    account_snapshot: dict[str, Any] = Field(default_factory=dict)
    status: str
    created_at: str


# =============================================================================
# Database Connection & Transaction Manager
# =============================================================================


class Database:
    """Thin SQLite connection helper with explicit BEGIN IMMEDIATE transaction support."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            isolation_level=None,  # Explicit transaction control
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def begin_immediate(self) -> Iterator[sqlite3.Connection]:
        """Acquire a RESERVED write lock upfront for atomic read-check-write invariants."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def health_check(self) -> bool:
        try:
            with self.connection() as conn:
                row = conn.execute("SELECT 1").fetchone()
                return bool(row and row[0] == 1)
        except sqlite3.Error:
            return False


# =============================================================================
# Domain Repositories
# =============================================================================


def _normalize_phone(phone: str) -> str:
    digits = "".join(ch for ch in phone if ch.isdigit())
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return digits


def _normalize_dob(raw_dob: str) -> str:
    cleaned = " ".join(raw_dob.strip().split())
    if not cleaned:
        return ""
    for fmt in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%m/%d/%Y",
        "%m-%d-%Y",
        "%B %d, %Y",
        "%b %d, %Y",
        "%B %d %Y",
        "%b %d %Y",
        "%d %B %Y",
        "%d %b %Y",
    ):
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue
    return cleaned


def _normalize_name(name: str) -> str:
    return " ".join(name.strip().lower().split())


class CustomerRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> CustomerRecord:
        raw_addr = json.loads(row["address_json"])
        raw_pms = json.loads(row["payment_methods_json"])
        return CustomerRecord(
            customer_id=row["customer_id"],
            full_name=row["full_name"],
            date_of_birth=row["date_of_birth"],
            email=row["email"],
            phone_number=row["phone_number"],
            address=Address(**raw_addr),
            account_status=row["account_status"],
            created_at=row["created_at"],
            payment_methods=[PaymentMethod(**pm) for pm in raw_pms],
            last_extension_date=row["last_extension_date"],
            goodwill_credit_used_this_year=float(row["goodwill_credit_used_this_year"]),
        )

    def list_all(self) -> list[CustomerRecord]:
        with self.db.connection() as conn:
            rows = conn.execute("SELECT * FROM customers ORDER BY customer_id ASC").fetchall()
            return [self._row_to_model(r) for r in rows]

    def get_by_id(self, customer_id: str) -> CustomerRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM customers WHERE UPPER(customer_id) = UPPER(?)",
                (customer_id.strip(),),
            ).fetchone()
            return self._row_to_model(row) if row else None

    def get_by_phone(self, phone_number: str) -> CustomerRecord | None:
        target = _normalize_phone(phone_number)
        if not target:
            return None
        with self.db.connection() as conn:
            # Check primary customer phone first, then associated line phone numbers.
            for row in conn.execute("SELECT * FROM customers").fetchall():
                if _normalize_phone(row["phone_number"]) == target:
                    return self._row_to_model(row)
            line_rows = conn.execute("SELECT customer_id, phone_number FROM lines").fetchall()
            for lrow in line_rows:
                if _normalize_phone(lrow["phone_number"]) == target:
                    crow = conn.execute(
                        "SELECT * FROM customers WHERE customer_id = ?",
                        (lrow["customer_id"],),
                    ).fetchone()
                    return self._row_to_model(crow) if crow else None
        return None

    def get_by_name_and_dob(self, full_name: str, date_of_birth: str) -> CustomerRecord | None:
        target_name = _normalize_name(full_name)
        target_dob = _normalize_dob(date_of_birth)
        if not target_name or not target_dob:
            return None
        with self.db.connection() as conn:
            for row in conn.execute("SELECT * FROM customers").fetchall():
                if (
                    _normalize_name(row["full_name"]) == target_name
                    and _normalize_dob(row["date_of_birth"]) == target_dob
                ):
                    return self._row_to_model(row)
            return None


class PlanRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> PlanRecord:
        return PlanRecord(
            plan_id=row["plan_id"],
            name=row["name"],
            data_limit_gb=float(row["data_limit_gb"]),
            price_per_month=float(row["price_per_month"]),
            data_refueling_price_per_gb=float(row["data_refueling_price_per_gb"]),
        )

    def list_all(self) -> list[PlanRecord]:
        with self.db.connection() as conn:
            rows = conn.execute("SELECT * FROM plans ORDER BY price_per_month ASC, plan_id ASC").fetchall()
            return [self._row_to_model(r) for r in rows]

    def get_by_id(self, plan_id: str) -> PlanRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM plans WHERE UPPER(plan_id) = UPPER(?)",
                (plan_id.strip(),),
            ).fetchone()
            return self._row_to_model(row) if row else None


class LineRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> LineRecord:
        plan = PlanRecord(
            plan_id=row["plan_id"],
            name=row["plan_name"],
            data_limit_gb=float(row["data_limit_gb"]),
            price_per_month=float(row["price_per_month"]),
            data_refueling_price_per_gb=float(row["data_refueling_price_per_gb"]),
        )
        device = None
        if row["device_id"] is not None and row["device_model"] is not None:
            device = DeviceRecord(
                device_id=row["device_id"],
                device_type=row["device_type"],
                model=row["device_model"],
                imei=row["imei"],
                is_esim_capable=bool(row["is_esim_capable"]),
                activated=bool(row["activated"]),
                activation_date=row["activation_date"],
                last_esim_transfer_date=row["last_esim_transfer_date"],
            )
        return LineRecord(
            line_id=row["line_id"],
            customer_id=row["customer_id"],
            phone_number=row["phone_number"],
            plan_id=row["plan_id"],
            device_id=row["device_id"],
            status=row["status"],
            data_used_gb=float(row["data_used_gb"]),
            data_refueling_gb=float(row["data_refueling_gb"]),
            roaming_enabled=bool(row["roaming_enabled"]),
            contract_end_date=row["contract_end_date"],
            last_plan_change_date=row["last_plan_change_date"],
            last_sim_replacement_date=row["last_sim_replacement_date"],
            suspension_start_date=row["suspension_start_date"],
            plan=plan,
            device=device,
        )

    _BASE_SELECT = """
        SELECT
            l.*,
            p.name AS plan_name,
            p.data_limit_gb,
            p.price_per_month,
            p.data_refueling_price_per_gb,
            d.device_type,
            d.model AS device_model,
            d.imei,
            d.is_esim_capable,
            d.activated,
            d.activation_date,
            d.last_esim_transfer_date
        FROM lines l
        JOIN plans p ON p.plan_id = l.plan_id
        LEFT JOIN devices d ON d.device_id = l.device_id
    """

    def list_all(self) -> list[LineRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(f"{self._BASE_SELECT} ORDER BY l.line_id ASC").fetchall()
            return [self._row_to_model(r) for r in rows]

    def list_by_customer(self, customer_id: str) -> list[LineRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                f"{self._BASE_SELECT} WHERE l.customer_id = ? ORDER BY l.line_id",
                (customer_id,),
            ).fetchall()
            return [self._row_to_model(r) for r in rows]

    def get_by_id(
        self, line_id: str, conn: sqlite3.Connection | None = None
    ) -> LineRecord | None:
        query = f"{self._BASE_SELECT} WHERE UPPER(l.line_id) = UPPER(?)"
        if conn is not None:
            row = conn.execute(query, (line_id.strip(),)).fetchone()
            return self._row_to_model(row) if row else None
        with self.db.connection() as c:
            row = c.execute(query, (line_id.strip(),)).fetchone()
            return self._row_to_model(row) if row else None

    def set_status(
        self,
        line_id: str,
        status: str,
        *,
        clear_suspension_date: bool = False,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        sql = (
            "UPDATE lines SET status = ?, suspension_start_date = NULL WHERE line_id = ?"
            if clear_suspension_date
            else "UPDATE lines SET status = ? WHERE line_id = ?"
        )
        if conn is not None:
            conn.execute(sql, (status, line_id))
            return
        with self.db.begin_immediate() as c:
            c.execute(sql, (status, line_id))


class BillRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> BillRecord:
        raw_items = json.loads(row["line_items_json"])
        return BillRecord(
            bill_id=row["bill_id"],
            customer_id=row["customer_id"],
            period_start=row["period_start"],
            period_end=row["period_end"],
            issue_date=row["issue_date"],
            due_date=row["due_date"],
            total_due=float(row["total_due"]),
            line_items=[BillLineItem(**item) for item in raw_items],
            status=row["status"],
        )

    def list_by_customer(
        self, customer_id: str, conn: sqlite3.Connection | None = None
    ) -> list[BillRecord]:
        sql = "SELECT * FROM bills WHERE customer_id = ? ORDER BY issue_date, bill_id"
        if conn is not None:
            rows = conn.execute(sql, (customer_id,)).fetchall()
            return [self._row_to_model(r) for r in rows]
        with self.db.connection() as c:
            rows = c.execute(sql, (customer_id,)).fetchall()
            return [self._row_to_model(r) for r in rows]

    def list_all(self) -> list[BillRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM bills ORDER BY customer_id ASC, issue_date ASC, bill_id ASC"
            ).fetchall()
            return [self._row_to_model(r) for r in rows]

    def get_by_id(
        self, bill_id: str, conn: sqlite3.Connection | None = None
    ) -> BillRecord | None:
        sql = "SELECT * FROM bills WHERE UPPER(bill_id) = UPPER(?)"
        if conn is not None:
            row = conn.execute(sql, (bill_id.strip(),)).fetchone()
            return self._row_to_model(row) if row else None
        with self.db.connection() as c:
            row = c.execute(sql, (bill_id.strip(),)).fetchone()
            return self._row_to_model(row) if row else None

    def get_awaiting_payment_for_customer(
        self, customer_id: str, conn: sqlite3.Connection | None = None
    ) -> BillRecord | None:
        sql = "SELECT * FROM bills WHERE customer_id = ? AND status = 'Awaiting Payment'"
        if conn is not None:
            row = conn.execute(sql, (customer_id,)).fetchone()
            return self._row_to_model(row) if row else None
        with self.db.connection() as c:
            row = c.execute(sql, (customer_id,)).fetchone()
            return self._row_to_model(row) if row else None

    def list_unpaid_overdue_for_customer(
        self, customer_id: str, conn: sqlite3.Connection | None = None
    ) -> list[BillRecord]:
        sql = """
            SELECT * FROM bills
            WHERE customer_id = ? AND status IN ('Overdue', 'Awaiting Payment')
            ORDER BY due_date, bill_id
        """
        if conn is not None:
            rows = conn.execute(sql, (customer_id,)).fetchall()
            return [self._row_to_model(r) for r in rows]
        with self.db.connection() as c:
            rows = c.execute(sql, (customer_id,)).fetchall()
            return [self._row_to_model(r) for r in rows]

    def list_disputed_for_customer(
        self, customer_id: str, conn: sqlite3.Connection | None = None
    ) -> list[BillRecord]:
        sql = """
            SELECT * FROM bills
            WHERE customer_id = ? AND status = 'Disputed'
            ORDER BY due_date, bill_id
        """
        if conn is not None:
            rows = conn.execute(sql, (customer_id,)).fetchall()
            return [self._row_to_model(r) for r in rows]
        with self.db.connection() as c:
            rows = c.execute(sql, (customer_id,)).fetchall()
            return [self._row_to_model(r) for r in rows]

    def update_status(
        self, bill_id: str, status: str, conn: sqlite3.Connection | None = None
    ) -> None:
        sql = "UPDATE bills SET status = ? WHERE bill_id = ?"
        if conn is not None:
            conn.execute(sql, (status, bill_id))
            return
        with self.db.begin_immediate() as c:
            c.execute(sql, (status, bill_id))


# =============================================================================
# Operational Repositories
# =============================================================================


class SessionRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            session_id=row["session_id"],
            customer_id=row["customer_id"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> MessageRecord:
        return MessageRecord(
            message_id=row["message_id"],
            session_id=row["session_id"],
            turn_id=row["turn_id"],
            role=row["role"],
            content=row["content"],
            tool_calls=json.loads(row["tool_calls_json"]) if row["tool_calls_json"] else None,
            citations=json.loads(row["citations_json"]) if row["citations_json"] else None,
            trace_id=row["trace_id"],
            created_at=row["created_at"],
        )

    def create(self, session_id: str | None = None) -> SessionRecord:
        sid = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.db.begin_immediate() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, customer_id, status, created_at, updated_at)
                VALUES (?, NULL, 'ACTIVE', ?, ?)
                """,
                (sid, now, now),
            )
        return SessionRecord(
            session_id=sid, customer_id=None, status="ACTIVE", created_at=now, updated_at=now
        )

    def get(self, session_id: str) -> SessionRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            return self._row_to_session(row) if row else None

    def bind_customer(self, session_id: str, customer_id: str) -> None:
        now = utc_now_iso()
        with self.db.begin_immediate() as conn:
            conn.execute(
                "UPDATE sessions SET customer_id = ?, updated_at = ? WHERE session_id = ?",
                (customer_id, now, session_id),
            )

    def close(self, session_id: str) -> None:
        now = utc_now_iso()
        with self.db.begin_immediate() as conn:
            conn.execute(
                "UPDATE sessions SET status = 'CLOSED', updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )

    def add_message(
        self,
        *,
        session_id: str,
        turn_id: str,
        role: str,
        content: str,
        tool_calls: list[dict[str, Any]] | None = None,
        citations: list[dict[str, Any]] | None = None,
        trace_id: str | None = None,
    ) -> MessageRecord:
        mid = f"msg_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.db.begin_immediate() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    message_id, session_id, turn_id, role, content,
                    tool_calls_json, citations_json, trace_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    session_id,
                    turn_id,
                    role,
                    content,
                    json.dumps(tool_calls) if tool_calls is not None else None,
                    json.dumps(citations) if citations is not None else None,
                    trace_id,
                    now,
                ),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, session_id)
            )
        return MessageRecord(
            message_id=mid,
            session_id=session_id,
            turn_id=turn_id,
            role=role,
            content=content,
            tool_calls=tool_calls,
            citations=citations,
            trace_id=trace_id,
            created_at=now,
        )

    def list_messages(self, session_id: str) -> list[MessageRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY rowid ASC",
                (session_id,),
            ).fetchall()
            return [self._row_to_message(r) for r in rows]

    def list_recent(
        self,
        *,
        customer_id: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List recent persisted sessions with message counts and last user message preview."""
        bounded_limit = max(1, min(limit, 100))
        with self.db.connection() as conn:
            if customer_id:
                rows = conn.execute(
                    """
                    SELECT
                        s.*,
                        (SELECT COUNT(*) FROM messages m
                         WHERE m.session_id = s.session_id AND m.role IN ('user', 'assistant')) AS message_count,
                        (SELECT m.content FROM messages m
                         WHERE m.session_id = s.session_id AND m.role = 'user'
                         ORDER BY m.rowid DESC LIMIT 1) AS last_user_message
                    FROM sessions s
                    WHERE UPPER(s.customer_id) = UPPER(?)
                    ORDER BY s.updated_at DESC, s.rowid DESC
                    LIMIT ?
                    """,
                    (customer_id.strip(), bounded_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT
                        s.*,
                        (SELECT COUNT(*) FROM messages m
                         WHERE m.session_id = s.session_id AND m.role IN ('user', 'assistant')) AS message_count,
                        (SELECT m.content FROM messages m
                         WHERE m.session_id = s.session_id AND m.role = 'user'
                         ORDER BY m.rowid DESC LIMIT 1) AS last_user_message
                    FROM sessions s
                    ORDER BY s.updated_at DESC, s.rowid DESC
                    LIMIT ?
                    """,
                    (bounded_limit,),
                ).fetchall()
            return [
                {
                    "session_id": r["session_id"],
                    "customer_id": r["customer_id"],
                    "status": r["status"],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                    "message_count": int(r["message_count"] or 0),
                    "last_user_message": r["last_user_message"],
                }
                for r in rows
            ]

    def get_recent_prior_exchanges(
        self,
        customer_id: str,
        *,
        exclude_session_id: str,
        limit_messages: int = 4,
    ) -> tuple[str | None, list[MessageRecord]]:
        """Return the last few user/assistant messages from the customer's most recent prior session."""
        with self.db.connection() as conn:
            prior = conn.execute(
                """
                SELECT s.session_id
                FROM sessions s
                WHERE s.customer_id = ?
                  AND s.session_id != ?
                  AND EXISTS (
                      SELECT 1 FROM messages m
                      WHERE m.session_id = s.session_id AND m.role IN ('user', 'assistant')
                  )
                ORDER BY s.updated_at DESC, s.rowid DESC
                LIMIT 1
                """,
                (customer_id, exclude_session_id),
            ).fetchone()
            if prior is None:
                return None, []
            prior_sid = str(prior["session_id"])
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT *, rowid AS _rid FROM messages
                    WHERE session_id = ? AND role IN ('user', 'assistant')
                    ORDER BY rowid DESC
                    LIMIT ?
                )
                ORDER BY _rid ASC
                """,
                (prior_sid, max(1, limit_messages)),
            ).fetchall()
            return prior_sid, [self._row_to_message(r) for r in rows]


class WorkflowRepository:
    ACTIVE_STATES = ("AWAITING_CONFIRMATION", "PROCESSING", "FAILED_RETRYABLE")

    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> WorkflowStateRecord:
        return WorkflowStateRecord(
            workflow_id=row["workflow_id"],
            customer_id=row["customer_id"],
            session_id=row["session_id"],
            workflow_type=row["workflow_type"],
            state=row["state"],
            created_turn_id=row["created_turn_id"],
            payload=json.loads(row["payload_json"]),
            updated_at=row["updated_at"],
        )

    def create(
        self,
        *,
        workflow_id: str,
        customer_id: str,
        session_id: str,
        workflow_type: str,
        state: str,
        created_turn_id: str,
        payload: dict[str, Any],
        conn: sqlite3.Connection | None = None,
    ) -> WorkflowStateRecord:
        now = utc_now_iso()
        sql = """
            INSERT INTO workflow_states (
                workflow_id, customer_id, session_id, workflow_type,
                state, created_turn_id, payload_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (
            workflow_id,
            customer_id,
            session_id,
            workflow_type,
            state,
            created_turn_id,
            json.dumps(payload),
            now,
        )
        if conn is not None:
            conn.execute(sql, params)
        else:
            with self.db.begin_immediate() as c:
                c.execute(sql, params)
        return WorkflowStateRecord(
            workflow_id=workflow_id,
            customer_id=customer_id,
            session_id=session_id,
            workflow_type=workflow_type,
            state=state,
            created_turn_id=created_turn_id,
            payload=payload,
            updated_at=now,
        )

    def get_active_for_customer(
        self,
        customer_id: str,
        workflow_type: str = "OVERDUE_BILL_PAYMENT",
        conn: sqlite3.Connection | None = None,
    ) -> WorkflowStateRecord | None:
        placeholders = ",".join("?" for _ in self.ACTIVE_STATES)
        sql = f"""
            SELECT * FROM workflow_states
            WHERE customer_id = ?
              AND workflow_type = ?
              AND state IN ({placeholders})
            ORDER BY updated_at DESC
            LIMIT 1
        """
        params = (customer_id, workflow_type, *self.ACTIVE_STATES)
        if conn is not None:
            row = conn.execute(sql, params).fetchone()
            return self._row_to_model(row) if row else None
        with self.db.connection() as c:
            row = c.execute(sql, params).fetchone()
            return self._row_to_model(row) if row else None

    def list_active_for_customer(self, customer_id: str) -> list[WorkflowStateRecord]:
        placeholders = ",".join("?" for _ in self.ACTIVE_STATES)
        sql = f"""
            SELECT * FROM workflow_states
            WHERE customer_id = ? AND state IN ({placeholders})
            ORDER BY updated_at DESC
        """
        with self.db.connection() as conn:
            rows = conn.execute(sql, (customer_id, *self.ACTIVE_STATES)).fetchall()
            return [self._row_to_model(r) for r in rows]

    def list_by_customer(self, customer_id: str) -> list[WorkflowStateRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM workflow_states WHERE customer_id = ? ORDER BY updated_at DESC",
                (customer_id,),
            ).fetchall()
            return [self._row_to_model(r) for r in rows]

    def list_active(self) -> list[WorkflowStateRecord]:
        placeholders = ",".join("?" for _ in self.ACTIVE_STATES)
        with self.db.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM workflow_states WHERE state IN ({placeholders}) ORDER BY updated_at DESC",
                self.ACTIVE_STATES,
            ).fetchall()
            return [self._row_to_model(r) for r in rows]

    def update_state(
        self,
        workflow_id: str,
        state: str,
        *,
        session_id: str | None = None,
        payload: dict[str, Any] | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        now = utc_now_iso()
        sets = ["state = ?", "updated_at = ?"]
        params: list[Any] = [state, now]
        if session_id is not None:
            sets.append("session_id = ?")
            params.append(session_id)
        if payload is not None:
            sets.append("payload_json = ?")
            params.append(json.dumps(payload))
        params.append(workflow_id)
        sql = f"UPDATE workflow_states SET {', '.join(sets)} WHERE workflow_id = ?"
        if conn is not None:
            conn.execute(sql, params)
            return
        with self.db.begin_immediate() as c:
            c.execute(sql, params)


class PaymentAttemptRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> PaymentAttemptRecord:
        return PaymentAttemptRecord(
            attempt_id=row["attempt_id"],
            idempotency_key=row["idempotency_key"],
            customer_id=row["customer_id"],
            bill_id=row["bill_id"],
            amount=float(row["amount"]),
            status=row["status"],
            gateway_receipt_id=row["gateway_receipt_id"],
            error_code=row["error_code"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def upsert_attempt(
        self,
        *,
        idempotency_key: str,
        customer_id: str,
        bill_id: str,
        amount: float,
        status: str,
        gateway_receipt_id: str | None = None,
        error_code: str | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> PaymentAttemptRecord:
        now = utc_now_iso()
        attempt_id = f"att_{uuid.uuid4().hex[:12]}"
        sql = """
            INSERT INTO payment_attempts (
                attempt_id, idempotency_key, customer_id, bill_id, amount,
                status, gateway_receipt_id, error_code, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(idempotency_key) DO UPDATE SET
                status = excluded.status,
                gateway_receipt_id = COALESCE(excluded.gateway_receipt_id, payment_attempts.gateway_receipt_id),
                error_code = excluded.error_code,
                updated_at = excluded.updated_at
        """
        params = (
            attempt_id,
            idempotency_key,
            customer_id,
            bill_id,
            amount,
            status,
            gateway_receipt_id,
            error_code,
            now,
            now,
        )
        if conn is not None:
            conn.execute(sql, params)
            row = conn.execute(
                "SELECT * FROM payment_attempts WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            return self._row_to_model(row)
        with self.db.begin_immediate() as c:
            c.execute(sql, params)
            row = c.execute(
                "SELECT * FROM payment_attempts WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            return self._row_to_model(row)

    def get_by_idempotency_key(
        self, idempotency_key: str, conn: sqlite3.Connection | None = None
    ) -> PaymentAttemptRecord | None:
        sql = "SELECT * FROM payment_attempts WHERE idempotency_key = ?"
        if conn is not None:
            row = conn.execute(sql, (idempotency_key,)).fetchone()
            return self._row_to_model(row) if row else None
        with self.db.connection() as c:
            row = c.execute(sql, (idempotency_key,)).fetchone()
            return self._row_to_model(row) if row else None


class GatewayLedgerRepository:
    """Separate repository for the simulated external payment processor ledger."""

    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> GatewayLedgerEntry:
        return GatewayLedgerEntry(
            idempotency_key=row["idempotency_key"],
            receipt_id=row["receipt_id"],
            customer_id=row["customer_id"],
            bill_id=row["bill_id"],
            amount=float(row["amount"]),
            committed_at=row["committed_at"],
        )

    def get_by_idempotency_key(self, idempotency_key: str) -> GatewayLedgerEntry | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM simulated_gateway_ledger WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            return self._row_to_model(row) if row else None

    def record_or_replay(
        self,
        *,
        idempotency_key: str,
        customer_id: str,
        bill_id: str,
        amount: float,
    ) -> tuple[GatewayLedgerEntry, bool]:
        """Atomically insert a charge or return the existing committed receipt.

        Returns (entry, replayed). Never modifies the local telecom `bills` table.
        """
        with self.db.begin_immediate() as conn:
            existing = conn.execute(
                "SELECT * FROM simulated_gateway_ledger WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                return self._row_to_model(existing), True

            receipt_id = f"rcpt_{uuid.uuid4().hex[:12]}"
            committed_at = utc_now_iso()
            conn.execute(
                """
                INSERT INTO simulated_gateway_ledger (
                    idempotency_key, receipt_id, customer_id, bill_id, amount, committed_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (idempotency_key, receipt_id, customer_id, bill_id, amount, committed_at),
            )
            return (
                GatewayLedgerEntry(
                    idempotency_key=idempotency_key,
                    receipt_id=receipt_id,
                    customer_id=customer_id,
                    bill_id=bill_id,
                    amount=amount,
                    committed_at=committed_at,
                ),
                False,
            )

    def count_entries(self, bill_id: str | None = None) -> int:
        with self.db.connection() as conn:
            if bill_id is not None:
                row = conn.execute(
                    "SELECT COUNT(*) FROM simulated_gateway_ledger WHERE bill_id = ?",
                    (bill_id,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) FROM simulated_gateway_ledger").fetchone()
            return int(row[0]) if row else 0

    def list_all(self) -> list[GatewayLedgerEntry]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM simulated_gateway_ledger ORDER BY committed_at DESC"
            ).fetchall()
            return [self._row_to_model(r) for r in rows]


class EscalationRepository:
    """Persists human agent transfer tickets and customer context handoff snapshots."""

    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> EscalationRecord:
        return EscalationRecord(
            escalation_id=row["escalation_id"],
            customer_id=row["customer_id"],
            session_id=row["session_id"],
            reason=row["reason"],
            summary_context=row["summary_context"],
            account_snapshot=json.loads(row["account_snapshot_json"]) if row["account_snapshot_json"] else {},
            status=row["status"],
            created_at=row["created_at"],
        )

    def create(
        self,
        *,
        session_id: str,
        reason: str,
        summary_context: str,
        customer_id: str | None = None,
        account_snapshot: dict[str, Any] | None = None,
    ) -> EscalationRecord:
        esc_id = f"ESC-{uuid.uuid4().hex[:6].upper()}"
        now = utc_now_iso()
        snapshot = account_snapshot or {}
        with self.db.begin_immediate() as conn:
            conn.execute(
                """
                INSERT INTO escalations (
                    escalation_id, customer_id, session_id, reason,
                    summary_context, account_snapshot_json, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?)
                """,
                (esc_id, customer_id, session_id, reason, summary_context, json.dumps(snapshot), now),
            )
        return EscalationRecord(
            escalation_id=esc_id,
            customer_id=customer_id,
            session_id=session_id,
            reason=reason,
            summary_context=summary_context,
            account_snapshot=snapshot,
            status="OPEN",
            created_at=now,
        )

    def list_open_for_customer(self, customer_id: str) -> list[EscalationRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM escalations
                WHERE customer_id = ? AND status = 'OPEN'
                ORDER BY created_at DESC
                """,
                (customer_id,),
            ).fetchall()
            return [self._row_to_model(r) for r in rows]

    def list_recent(self, limit: int = 20) -> list[EscalationRecord]:
        bounded = max(1, min(limit, 100))
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM escalations ORDER BY created_at DESC LIMIT ?",
                (bounded,),
            ).fetchall()
            return [self._row_to_model(r) for r in rows]
