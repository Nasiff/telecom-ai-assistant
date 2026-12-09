"""Phase 1 unit tests: corpus seeding, repository lookups, and SQLite constraints."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.db.repositories import (
    BillRepository,
    CustomerRepository,
    Database,
    LineRepository,
)
from src.db.seed_db import seed_database

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def test_seed_loads_corpus_and_c1002_b1005(
    tmp_db_path: Path,
    customer_repo: CustomerRepository,
    line_repo: LineRepository,
    bill_repo: BillRepository,
) -> None:
    c1002 = customer_repo.get_by_id("C1002")
    assert c1002 is not None
    assert c1002.full_name == "Sarah Johnson"
    assert c1002.date_of_birth == "1990-11-22"
    assert c1002.phone_number == "555-123-1002"
    assert len(c1002.payment_methods) == 2
    assert c1002.payment_methods[0].account_number_last_4 == "1234"

    lines = line_repo.list_by_customer("C1002")
    assert len(lines) == 5
    assert [line.line_id for line in lines] == ["L1004", "L1005", "L1006", "L1007", "L1008"]
    assert all(line.plan is not None and line.plan.name == "Unlimited Plus" for line in lines)
    assert lines[0].device is not None and lines[0].device.model == "Galaxy S23"

    b1005 = bill_repo.get_by_id("B1005")
    assert b1005 is not None
    assert b1005.customer_id == "C1002"
    assert b1005.status == "Overdue"
    assert b1005.total_due == 425.0
    assert b1005.due_date == "2025-02-26"
    assert len(b1005.line_items) == 1


def test_seed_is_idempotent_and_preserves_runtime_mutations(
    tmp_db_path: Path,
    bill_repo: BillRepository,
) -> None:
    bill_repo.update_status("B1005", "Awaiting Payment")
    counts = seed_database(tmp_db_path, DATA_DIR / "db.toml")
    assert counts == {"plans": 5, "devices": 9, "customers": 4, "lines": 9, "bills": 6}
    # Re-seeding must NOT revert runtime mutations across restarts
    b1005 = bill_repo.get_by_id("B1005")
    assert b1005 is not None
    assert b1005.status == "Awaiting Payment"


def test_customer_lookup_by_phone_and_line_phone_and_name_dob(
    customer_repo: CustomerRepository,
) -> None:
    # Primary contact phone
    by_primary = customer_repo.get_by_phone("555-123-1002")
    assert by_primary is not None and by_primary.customer_id == "C1002"

    # Associated line phone number
    by_line = customer_repo.get_by_phone("555-123-2004")
    assert by_line is not None and by_line.customer_id == "C1002"

    # Name + DOB (case-insensitive)
    by_name_dob = customer_repo.get_by_name_and_dob("sarah johnson", "1990-11-22")
    assert by_name_dob is not None and by_name_dob.customer_id == "C1002"

    # Wrong DOB fails
    assert customer_repo.get_by_name_and_dob("Sarah Johnson", "1990-01-01") is None


def test_sqlite_partial_unique_index_blocks_two_awaiting_bills(
    db: Database,
    bill_repo: BillRepository,
) -> None:
    # C1002 has B1004 (Paid) and B1005 (Overdue). Mark B1005 Awaiting Payment first.
    bill_repo.update_status("B1005", "Awaiting Payment")
    # Attempting to also set B1004 to Awaiting Payment for C1002 must fail at DB layer.
    with pytest.raises(sqlite3.IntegrityError):
        bill_repo.update_status("B1004", "Awaiting Payment")
