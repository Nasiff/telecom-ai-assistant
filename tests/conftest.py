"""Shared pytest fixtures using isolated temporary SQLite databases seeded from real data/db.toml."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from src.config import Settings
from src.db.repositories import (
    BillRepository,
    CustomerRepository,
    Database,
    GatewayLedgerRepository,
    LineRepository,
    PaymentAttemptRepository,
    SessionRepository,
    WorkflowRepository,
)
from src.db.seed_db import seed_database

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


@pytest.fixture()
def tmp_db_path(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_telecom.db"
    seed_database(db_file, DATA_DIR / "db.toml")
    return db_file


@pytest.fixture()
def test_settings(tmp_db_path: Path) -> Settings:
    return Settings(
        LLM_MODE="mock",
        REFERENCE_DATE=date(2025, 2, 25),
        DB_PATH=tmp_db_path,
        DATA_DIR=DATA_DIR,
        PAYMENT_FAULT_MODE="NONE",
        PAYMENT_TRANSIENT_FAILURES=2,
        PAYMENT_RETRY_MAX_ATTEMPTS=3,
        PAYMENT_RETRY_BASE_DELAY_SECONDS=0.001,
        PAYMENT_CIRCUIT_FAILURE_THRESHOLD=3,
        PAYMENT_CIRCUIT_COOLDOWN_SECONDS=0.05,
    )


@pytest.fixture()
def db(tmp_db_path: Path) -> Database:
    return Database(tmp_db_path)


@pytest.fixture()
def customer_repo(db: Database) -> CustomerRepository:
    return CustomerRepository(db)


@pytest.fixture()
def line_repo(db: Database) -> LineRepository:
    return LineRepository(db)


@pytest.fixture()
def bill_repo(db: Database) -> BillRepository:
    return BillRepository(db)


@pytest.fixture()
def session_repo(db: Database) -> SessionRepository:
    return SessionRepository(db)


@pytest.fixture()
def workflow_repo(db: Database) -> WorkflowRepository:
    return WorkflowRepository(db)


@pytest.fixture()
def attempt_repo(db: Database) -> PaymentAttemptRepository:
    return PaymentAttemptRepository(db)


@pytest.fixture()
def ledger_repo(db: Database) -> GatewayLedgerRepository:
    return GatewayLedgerRepository(db)
