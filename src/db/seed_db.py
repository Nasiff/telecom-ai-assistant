"""Idempotent SQLite database initializer and seeder from data/db.toml."""

from __future__ import annotations

import argparse
import json
import sqlite3
import tomllib
from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def apply_schema(conn: sqlite3.Connection) -> None:
    """Create all domain, operational, and ledger tables and constraints."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    conn.executescript(schema_sql)
    conn.execute("PRAGMA foreign_keys = ON;")


def _insert_corpus_rows(conn: sqlite3.Connection, corpus: dict) -> None:
    """Insert seeded domain rows from parsed db.toml using INSERT OR IGNORE."""
    # Build line_id -> customer_id ownership map from customers[].line_ids
    line_to_customer: dict[str, str] = {}
    for customer in corpus.get("customers", []):
        cid = customer["customer_id"]
        for line_id in customer.get("line_ids", []):
            line_to_customer[line_id] = cid

    for plan in corpus.get("plans", []):
        conn.execute(
            """
            INSERT OR IGNORE INTO plans (
                plan_id, name, data_limit_gb, price_per_month, data_refueling_price_per_gb
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                plan["plan_id"],
                plan["name"],
                float(plan["data_limit_gb"]),
                float(plan["price_per_month"]),
                float(plan["data_refueling_price_per_gb"]),
            ),
        )

    for device in corpus.get("devices", []):
        conn.execute(
            """
            INSERT OR IGNORE INTO devices (
                device_id, device_type, model, imei, is_esim_capable,
                activated, activation_date, last_esim_transfer_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                device["device_id"],
                device["device_type"],
                device["model"],
                device.get("imei"),
                int(bool(device["is_esim_capable"])),
                int(bool(device["activated"])),
                device.get("activation_date"),
                device.get("last_esim_transfer_date"),
            ),
        )

    for customer in corpus.get("customers", []):
        conn.execute(
            """
            INSERT OR IGNORE INTO customers (
                customer_id, full_name, date_of_birth, email, phone_number,
                address_json, account_status, created_at, payment_methods_json,
                last_extension_date, goodwill_credit_used_this_year
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                customer["customer_id"],
                customer["full_name"],
                customer["date_of_birth"],
                customer["email"],
                customer["phone_number"],
                json.dumps(customer.get("address", {})),
                customer["account_status"],
                customer["created_at"],
                json.dumps(customer.get("payment_methods", [])),
                customer.get("last_extension_date"),
                float(customer.get("goodwill_credit_used_this_year", 0.0)),
            ),
        )

    for line in corpus.get("lines", []):
        line_id = line["line_id"]
        owner_id = line_to_customer.get(line_id)
        if owner_id is None:
            raise ValueError(f"Line {line_id} has no owning customer in db.toml")
        conn.execute(
            """
            INSERT OR IGNORE INTO lines (
                line_id, customer_id, phone_number, plan_id, device_id,
                status, data_used_gb, data_refueling_gb, roaming_enabled,
                contract_end_date, last_plan_change_date,
                last_sim_replacement_date, suspension_start_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                line_id,
                owner_id,
                line["phone_number"],
                line["plan_id"],
                line.get("device_id"),
                line["status"],
                float(line.get("data_used_gb", 0.0)),
                float(line.get("data_refueling_gb", 0.0)),
                int(bool(line.get("roaming_enabled", False))),
                line["contract_end_date"],
                line.get("last_plan_change_date"),
                line.get("last_sim_replacement_date"),
                line.get("suspension_start_date"),
            ),
        )

    for bill in corpus.get("bills", []):
        conn.execute(
            """
            INSERT OR IGNORE INTO bills (
                bill_id, customer_id, period_start, period_end,
                issue_date, due_date, total_due, line_items_json, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                bill["bill_id"],
                bill["customer_id"],
                bill["period_start"],
                bill["period_end"],
                bill["issue_date"],
                bill["due_date"],
                float(bill["total_due"]),
                json.dumps(bill.get("line_items", [])),
                bill["status"],
            ),
        )


def _count_domain_tables(conn: sqlite3.Connection) -> dict[str, int]:
    counts: dict[str, int] = {}
    for table in ("plans", "devices", "customers", "lines", "bills"):
        row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        counts[table] = int(row[0]) if row else 0
    return counts


def seed_database(
    db_path: Path | str,
    toml_path: Path | str,
    *,
    force_reset: bool = False,
) -> dict[str, int]:
    """Idempotently load data/db.toml into SQLite without clobbering live mutations.

    When force_reset=True, existing DB file is removed before recreating and seeding.
    Returns counts of records present in each seeded domain table.
    """
    db_file = Path(db_path)
    toml_file = Path(toml_path)

    if force_reset and db_file.exists():
        db_file.unlink()
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{db_file}{suffix}")
            if sidecar.exists():
                sidecar.unlink()

    db_file.parent.mkdir(parents=True, exist_ok=True)

    with toml_file.open("rb") as f:
        corpus = tomllib.load(f)

    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        apply_schema(conn)

        with conn:
            _insert_corpus_rows(conn, corpus)

        return _count_domain_tables(conn)
    finally:
        conn.close()


# FK-safe deletion order for atomic in-place resets while the API server is running
_RESET_DELETE_ORDER = (
    "simulated_gateway_ledger",
    "payment_attempts",
    "workflow_states",
    "escalations",
    "messages",
    "sessions",
    "bills",
    "lines",
    "customers",
    "devices",
    "plans",
)


def reset_database(db_path: Path | str, toml_path: Path | str) -> dict[str, int]:
    """Atomically wipe all runtime + domain tables in-place and re-seed from data/db.toml.

    Safe to invoke while the FastAPI server is running (no file unlinking).
    """
    db_file = Path(db_path)
    toml_file = Path(toml_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    with toml_file.open("rb") as f:
        corpus = tomllib.load(f)

    conn = sqlite3.connect(str(db_file), isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        apply_schema(conn)

        conn.execute("BEGIN IMMEDIATE;")
        try:
            for table in _RESET_DELETE_ORDER:
                conn.execute(f"DELETE FROM {table};")
            _insert_corpus_rows(conn, corpus)
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise

        return _count_domain_tables(conn)
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed telecom SQLite database from db.toml")
    parser.add_argument("--db-path", default="./telecom_support.db", help="Target SQLite path")
    parser.add_argument("--toml-path", default="./data/db.toml", help="Source db.toml path")
    parser.add_argument("--reset", action="store_true", help="Drop and re-seed from scratch")
    args = parser.parse_args()
    counts = seed_database(args.db_path, args.toml_path, force_reset=args.reset)
    print(f"Seeded {args.db_path}: {json.dumps(counts)}")


if __name__ == "__main__":
    main()
