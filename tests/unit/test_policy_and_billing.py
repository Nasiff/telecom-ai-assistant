"""Phase 3 unit tests: PolicyGuard, PaymentGateway resilience/ledger, and BillingService."""

from __future__ import annotations

import threading
import time
from datetime import date
from pathlib import Path

from src.db.repositories import (
    BillRecord,
    BillRepository,
    CustomerRepository,
    Database,
    GatewayLedgerRepository,
    LineRecord,
    LineRepository,
    PaymentAttemptRepository,
    PaymentMethod,
    SessionRepository,
    WorkflowRepository,
    WorkflowStateRecord,
)
from src.services.account_service import AccountService
from src.services.billing_service import BillingService
from src.services.payment_gateway import (
    CircuitBreaker,
    CircuitState,
    FaultMode,
    SimulatedPaymentGateway,
)
from src.services.policy_guard import PolicyGuard


def _make_billing_stack(
    db: Database,
    *,
    fault_mode: FaultMode = FaultMode.NONE,
    transient_failures: int = 2,
    cooldown_seconds: float = 0.05,
    reference_date: date = date(2025, 2, 25),
) -> tuple[BillingService, SimulatedPaymentGateway, GatewayLedgerRepository, BillRepository, WorkflowRepository, SessionRepository]:
    bill_repo = BillRepository(db)
    line_repo = LineRepository(db)
    workflow_repo = WorkflowRepository(db)
    attempt_repo = PaymentAttemptRepository(db)
    ledger_repo = GatewayLedgerRepository(db)
    session_repo = SessionRepository(db)
    gateway = SimulatedPaymentGateway(
        ledger_repo,
        fault_mode=fault_mode,
        transient_failures=transient_failures,
        retry_max_attempts=3,
        retry_base_delay_seconds=0.001,
        circuit_failure_threshold=3,
        circuit_cooldown_seconds=cooldown_seconds,
    )
    billing = BillingService(
        db=db,
        bill_repo=bill_repo,
        line_repo=line_repo,
        workflow_repo=workflow_repo,
        attempt_repo=attempt_repo,
        payment_gateway=gateway,
        reference_date=reference_date,
    )
    return billing, gateway, ledger_repo, bill_repo, workflow_repo, session_repo


def test_ac4_policy_blocks_non_overdue_and_second_awaiting_bill(db: Database) -> None:
    billing, _, _, bill_repo, _, session_repo = _make_billing_stack(db)
    sess = session_repo.create()

    # Non-overdue bills: Paid (B1004), Issued (B1002), Draft (B1003), Disputed (B1006)
    for cid, bid in [("C1002", "B1004"), ("C1001", "B1002"), ("C1001", "B1003"), ("C1003", "B1006")]:
        ok, _, err, _ = billing.send_payment_request(
            customer_id=cid, bill_id=bid, session_id=sess.session_id, turn_id="t1"
        )
        assert not ok
        assert err == "POLICY_VIOLATION"

    # Cross-customer ownership block
    ok, _, err, _ = billing.send_payment_request(
        customer_id="C1001", bill_id="B1005", session_id=sess.session_id, turn_id="t1"
    )
    assert not ok
    assert err == "POLICY_VIOLATION"

    # Put B1005 in Awaiting Payment, then try marking a second overdue bill for C1002
    ok1, _, err1, _ = billing.send_payment_request(
        customer_id="C1002", bill_id="B1005", session_id=sess.session_id, turn_id="t1"
    )
    assert ok1 and err1 is None

    # Create a second overdue bill for C1002 to verify single-awaiting-bill enforcement
    with db.begin_immediate() as conn:
        conn.execute(
            """
            INSERT INTO bills (
                bill_id, customer_id, period_start, period_end,
                issue_date, due_date, total_due, line_items_json, status
            ) VALUES ('B1999', 'C1002', '2024-12-01', '2024-12-31',
                      '2024-12-05', '2024-12-19', 100.0, '[]', 'Overdue')
            """
        )

    ok2, _, err2, msg2 = billing.send_payment_request(
        customer_id="C1002", bill_id="B1999", session_id=sess.session_id, turn_id="t2"
    )
    assert not ok2
    assert err2 == "POLICY_VIOLATION"
    assert "Awaiting Payment" in (msg2 or "")
    assert bill_repo.get_by_id("B1999").status == "Overdue"


def test_turn_lock_confirmation_and_cancel_flow(db: Database) -> None:
    billing, _, ledger_repo, bill_repo, workflow_repo, session_repo = _make_billing_stack(db)
    sess = session_repo.create()

    ok, data, err, _ = billing.send_payment_request(
        customer_id="C1002", bill_id="B1005", session_id=sess.session_id, turn_id="turn_1"
    )
    assert ok and err is None
    assert data["bill_status"] == "Awaiting Payment"
    assert data["workflow_state"] == "AWAITING_CONFIRMATION"

    # Same-turn confirmation must be hard-blocked
    ok_same, _, err_same, _ = billing.confirm_and_make_payment(
        customer_id="C1002", bill_id="B1005", session_id=sess.session_id, turn_id="turn_1"
    )
    assert not ok_same
    assert err_same == "CONFIRMATION_REQUIRED"
    assert bill_repo.get_by_id("B1005").status == "Awaiting Payment"
    assert ledger_repo.count_entries("B1005") == 0

    # Cancel reverts bill to Overdue and marks workflow CANCELLED
    ok_cancel, cancel_data, _, _ = billing.cancel_payment_request(
        customer_id="C1002", bill_id="B1005"
    )
    assert ok_cancel
    assert cancel_data["bill_status"] == "Overdue"
    assert cancel_data["workflow_state"] == "CANCELLED"
    assert bill_repo.get_by_id("B1005").status == "Overdue"

    # Re-initiate on turn_2 and confirm on turn_3
    ok_re, _, _, _ = billing.send_payment_request(
        customer_id="C1002", bill_id="B1005", session_id=sess.session_id, turn_id="turn_2"
    )
    assert ok_re
    ok_pay, pay_data, err_pay, _ = billing.confirm_and_make_payment(
        customer_id="C1002", bill_id="B1005", session_id=sess.session_id, turn_id="turn_3"
    )
    assert ok_pay and err_pay is None
    assert pay_data["bill_status"] == "Paid"
    assert pay_data["verified_paid"] is True
    assert bill_repo.get_by_id("B1005").status == "Paid"
    assert ledger_repo.count_entries("B1005") == 1
    assert workflow_repo.get_active_for_customer("C1002") is None


def test_ac6_transient_503_retries_and_timeout_after_commit_reconciliation(
    tmp_db_path: Path, db: Database
) -> None:
    # Part 1: TRANSIENT_503 fails twice then succeeds on 3rd attempt
    billing, _, ledger_repo, bill_repo, _, session_repo = _make_billing_stack(
        db, fault_mode=FaultMode.TRANSIENT_503, transient_failures=2
    )
    sess = session_repo.create()
    assert billing.send_payment_request(
        customer_id="C1002", bill_id="B1005", session_id=sess.session_id, turn_id="t1"
    )[0]
    ok, data, err, _ = billing.confirm_and_make_payment(
        customer_id="C1002", bill_id="B1005", session_id=sess.session_id, turn_id="t2"
    )
    assert ok and err is None
    assert data["retry_count"] == 2
    assert bill_repo.get_by_id("B1005").status == "Paid"
    assert ledger_repo.count_entries("B1005") == 1

    # Part 2: TIMEOUT_AFTER_COMMIT split-brain across simulated process restart
    with db.begin_immediate() as conn:
        conn.execute(
            """
            INSERT INTO bills (
                bill_id, customer_id, period_start, period_end,
                issue_date, due_date, total_due, line_items_json, status
            ) VALUES ('B2005', 'C1002', '2025-03-01', '2025-03-31',
                      '2025-03-05', '2025-03-19', 425.0, '[]', 'Overdue')
            """
        )

    billing_timeout, _, _, _, wf_repo_1, _ = _make_billing_stack(
        db, fault_mode=FaultMode.TIMEOUT_AFTER_COMMIT
    )
    assert billing_timeout.send_payment_request(
        customer_id="C1002", bill_id="B2005", session_id=sess.session_id, turn_id="t3"
    )[0]
    ok_to, to_data, err_to, _ = billing_timeout.confirm_and_make_payment(
        customer_id="C1002", bill_id="B2005", session_id=sess.session_id, turn_id="t4"
    )
    assert not ok_to
    assert err_to == "SERVICE_UNAVAILABLE"
    assert to_data["workflow_state"] == "FAILED_RETRYABLE"
    # Split-brain state verified: external ledger committed, local bill still Awaiting Payment
    assert ledger_repo.count_entries("B2005") == 1
    assert bill_repo.get_by_id("B2005").status == "Awaiting Payment"
    wf_before = wf_repo_1.get_active_for_customer("C1002")
    assert wf_before is not None and wf_before.state == "FAILED_RETRYABLE"

    # Simulated full process restart with fresh Database + Gateway + BillingService instances
    restarted_db = Database(tmp_db_path)
    restarted_billing, _, restarted_ledger, restarted_bills, restarted_wf, restarted_sessions = (
        _make_billing_stack(restarted_db, fault_mode=FaultMode.NONE)
    )
    new_sess = restarted_sessions.create()
    ok_retry, retry_data, err_retry, _ = restarted_billing.confirm_and_make_payment(
        customer_id="C1002", bill_id="B2005", session_id=new_sess.session_id, turn_id="t5"
    )
    assert ok_retry and err_retry is None
    assert retry_data["replayed_idempotent_receipt"] is True
    assert retry_data["bill_status"] == "Paid"
    assert restarted_bills.get_by_id("B2005").status == "Paid"
    assert restarted_ledger.count_entries("B2005") == 1
    assert restarted_wf.get_active_for_customer("C1002") is None


def test_ac7_hard_outage_circuit_breaker_and_graceful_recovery(db: Database) -> None:
    billing, gateway, ledger_repo, bill_repo, workflow_repo, session_repo = _make_billing_stack(
        db, fault_mode=FaultMode.HARD_OUTAGE, cooldown_seconds=0.05
    )
    account_svc = AccountService(
        CustomerRepository(db), LineRepository(db), bill_repo, workflow_repo
    )
    sess = session_repo.create()

    assert billing.send_payment_request(
        customer_id="C1002", bill_id="B1005", session_id=sess.session_id, turn_id="t1"
    )[0]

    # Fails 3 attempts -> trips circuit breaker OPEN
    ok, data, err, _ = billing.confirm_and_make_payment(
        customer_id="C1002", bill_id="B1005", session_id=sess.session_id, turn_id="t2"
    )
    assert not ok
    assert err == "SERVICE_UNAVAILABLE"
    assert gateway.circuit_state == CircuitState.OPEN
    assert data["circuit_state"] == "OPEN"
    assert bill_repo.get_by_id("B1005").status == "Awaiting Payment"
    assert ledger_repo.count_entries("B1005") == 0

    # Immediate retry short-circuits with CIRCUIT_OPEN
    ok_fast, data_fast, _, _ = billing.confirm_and_make_payment(
        customer_id="C1002", bill_id="B1005", session_id=sess.session_id, turn_id="t3"
    )
    assert not ok_fast
    assert data_fast["gateway_error_code"] == "CIRCUIT_OPEN"

    # Read-only account lookup continues working cleanly during outage
    ok_acc, acc_data, _, _ = account_svc.get_account_summary("C1002")
    assert ok_acc
    assert acc_data["customer"]["customer_id"] == "C1002"

    # Wait for circuit cooldown -> HALF_OPEN, clear outage -> payment recovers cleanly
    time.sleep(0.06)
    assert gateway.circuit_state == CircuitState.HALF_OPEN
    gateway.configure_fault(FaultMode.NONE)

    ok_rec, rec_data, err_rec, _ = billing.confirm_and_make_payment(
        customer_id="C1002", bill_id="B1005", session_id=sess.session_id, turn_id="t4"
    )
    assert ok_rec and err_rec is None
    assert rec_data["bill_status"] == "Paid"
    assert gateway.circuit_state == CircuitState.CLOSED
    assert ledger_repo.count_entries("B1005") == 1


def test_ac8_line_resumption_and_reference_date_contract_expiry(db: Database) -> None:
    # C1001 has suspended line L1003 (contract_end_date = 2026-06-30) and no overdue bills
    billing_ok, _, _, _, _, _ = _make_billing_stack(db, reference_date=date(2025, 2, 25))
    ok, data, err, _ = billing_ok.resume_line(customer_id="C1001", line_id="L1003")
    assert ok and err is None
    assert data["status"] == "Active"
    assert data["action_required"] == "REBOOT_DEVICE"
    assert "reboot" in data["customer_instruction"].lower()

    # C1003 has suspended line L1009 (contract_end_date = 2026-08-15).
    # First block when an unpaid overdue bill exists:
    with db.begin_immediate() as conn:
        conn.execute(
            """
            INSERT INTO bills (
                bill_id, customer_id, period_start, period_end,
                issue_date, due_date, total_due, line_items_json, status
            ) VALUES ('B9001', 'C1003', '2025-01-01', '2025-01-31',
                      '2025-01-05', '2025-01-19', 65.0, '[]', 'Overdue')
            """
        )
    ok_unpaid, _, err_unpaid, msg_unpaid = billing_ok.resume_line(
        customer_id="C1003", line_id="L1009"
    )
    assert not ok_unpaid
    assert err_unpaid == "POLICY_VIOLATION"
    assert "overdue" in (msg_unpaid or "").lower()

    # Mark overdue bill Paid, then test expired contract against reference_date > 2026-08-15
    with db.begin_immediate() as conn:
        conn.execute("UPDATE bills SET status = 'Paid' WHERE bill_id = 'B9001'")
    billing_expired, _, _, _, _, _ = _make_billing_stack(db, reference_date=date(2026, 9, 1))
    ok_exp, _, err_exp, msg_exp = billing_expired.resume_line(
        customer_id="C1003", line_id="L1009"
    )
    assert not ok_exp
    assert err_exp == "POLICY_VIOLATION"
    assert "contract ended" in (msg_exp or "").lower()


def test_cancel_after_timeout_after_commit_reconciles_instead_of_double_charging(db: Database) -> None:
    billing, gateway, ledger_repo, bill_repo, workflow_repo, session_repo = _make_billing_stack(
        db, fault_mode=FaultMode.TIMEOUT_AFTER_COMMIT, cooldown_seconds=0.05
    )
    sess = session_repo.create()

    assert billing.send_payment_request(
        customer_id="C1002", bill_id="B1005", session_id=sess.session_id, turn_id="t1"
    )[0]

    # Trigger split-brain: external ledger commits charge, caller sees timeout
    ok_to, _, err_to, _ = billing.confirm_and_make_payment(
        customer_id="C1002", bill_id="B1005", session_id=sess.session_id, turn_id="t2"
    )
    assert not ok_to and err_to == "SERVICE_UNAVAILABLE"
    assert ledger_repo.count_entries("B1005") == 1
    assert bill_repo.get_by_id("B1005").status == "Awaiting Payment"

    # While gateway is in HARD_OUTAGE, cancelling must be refused so bill is not blindly reopened
    gateway.configure_fault(FaultMode.HARD_OUTAGE, reset_circuit=True)
    ok_cancel_down, _, err_cancel_down, _ = billing.cancel_payment_request(
        customer_id="C1002", bill_id="B1005"
    )
    assert not ok_cancel_down
    assert err_cancel_down == "SERVICE_UNAVAILABLE"
    assert bill_repo.get_by_id("B1005").status == "Awaiting Payment"

    # Once gateway is reachable again, cancelling detects the committed charge and reconciles to Paid
    gateway.configure_fault(FaultMode.NONE, reset_circuit=True)
    ok_cancel, cancel_data, err_cancel, msg_cancel = billing.cancel_payment_request(
        customer_id="C1002", bill_id="B1005"
    )
    assert not ok_cancel
    assert err_cancel == "POLICY_VIOLATION"
    assert cancel_data["reconciled_already_paid"] is True
    assert cancel_data["bill_status"] == "Paid"
    assert cancel_data["verified_paid"] is True
    assert "already completed" in (msg_cancel or "").lower()
    assert bill_repo.get_by_id("B1005").status == "Paid"
    assert ledger_repo.count_entries("B1005") == 1
    assert workflow_repo.get_active_for_customer("C1002") is None


def test_resume_line_blocks_suspended_account_and_disputed_bill(db: Database) -> None:
    # C1003 has account_status='Suspended', line L1009='Suspended' (contract 2026-08-15), bill B1006='Disputed'
    billing, _, _, _, _, _ = _make_billing_stack(db, reference_date=date(2025, 2, 25))
    ok, _, err, msg = billing.resume_line(customer_id="C1003", line_id="L1009")
    assert not ok
    assert err == "POLICY_VIOLATION"
    assert "suspended" in (msg or "").lower()
    assert "B1006" in (msg or "")


def test_circuit_breaker_thread_safety_under_concurrent_failures() -> None:
    breaker = CircuitBreaker(failure_threshold=10, cooldown_seconds=30.0)
    errors: list[Exception] = []

    def worker() -> None:
        try:
            for _ in range(5):
                breaker.allow_request()
                breaker.record_failure()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert breaker.consecutive_failures == 20
    assert breaker.state == CircuitState.OPEN
    assert breaker.allow_request() is False


def test_policy_guard_payment_method_expiry_fail_closed_and_last4_edge_cases() -> None:
    ref = date(2025, 2, 25)

    # Malformed expiration dates must fail closed (never treated as valid)
    for bad_exp in ("", "invalid", "13/2026", "00/2026", "12/26", "2026-12"):
        pm = PaymentMethod(method_type="Credit Card", account_number_last_4="4242", expiration_date=bad_exp)
        decision, selected = PolicyGuard.select_and_validate_payment_method(
            payment_methods=[pm], requested_last4=None, reference_date=ref
        )
        assert not decision.allowed
        assert decision.error_code == "POLICY_VIOLATION"
        assert selected is None

        decision_req, selected_req = PolicyGuard.select_and_validate_payment_method(
            payment_methods=[pm], requested_last4="4242", reference_date=ref
        )
        assert not decision_req.allowed
        assert "invalid expiration date" in (decision_req.message or "").lower()
        assert selected_req is None

    # Same-month expiry (02/2025) is valid; prior month (01/2025) is expired
    same_month = PaymentMethod(method_type="Debit Card", account_number_last_4="1111", expiration_date="02/2025")
    ok_same, sel_same = PolicyGuard.select_and_validate_payment_method(
        payment_methods=[same_month], requested_last4="1111", reference_date=ref
    )
    assert ok_same.allowed and sel_same == same_month

    prior_month = PaymentMethod(method_type="Debit Card", account_number_last_4="1111", expiration_date="01/2025")
    ok_prior, sel_prior = PolicyGuard.select_and_validate_payment_method(
        payment_methods=[prior_month], requested_last4="1111", reference_date=ref
    )
    assert not ok_prior.allowed and sel_prior is None

    # Non-digit or short requested_last4 is rejected cleanly
    for bad_last4 in ("visa", "12", "****"):
        dec_bad, sel_bad = PolicyGuard.select_and_validate_payment_method(
            payment_methods=[same_month], requested_last4=bad_last4, reference_date=ref
        )
        assert not dec_bad.allowed
        assert dec_bad.error_code == "POLICY_VIOLATION"
        assert sel_bad is None

    # Duplicate last-4 where first card is expired and second is valid selects the valid card
    dup_expired = PaymentMethod(method_type="Credit Card", account_number_last_4="9999", expiration_date="01/2024")
    dup_valid = PaymentMethod(method_type="Debit Card", account_number_last_4="9999", expiration_date="12/2026")
    dec_dup, sel_dup = PolicyGuard.select_and_validate_payment_method(
        payment_methods=[dup_expired, dup_valid], requested_last4="9999", reference_date=ref
    )
    assert dec_dup.allowed
    assert sel_dup == dup_valid


def test_policy_guard_blocks_non_positive_bill_amount_and_terminal_workflow_confirmation() -> None:
    zero_bill = BillRecord(
        bill_id="B9000",
        customer_id="C1002",
        period_start="2025-01-01",
        period_end="2025-01-31",
        issue_date="2025-01-05",
        due_date="2025-01-19",
        total_due=0.0,
        status="Overdue",
    )
    dec_zero = PolicyGuard.check_payment_request_eligibility(
        bill=zero_bill, customer_id="C1002", existing_awaiting_bill=None
    )
    assert not dec_zero.allowed
    assert dec_zero.error_code == "POLICY_VIOLATION"

    for terminal_state in ("COMPLETED", "CANCELLED"):
        wf = WorkflowStateRecord(
            workflow_id="wf_term",
            customer_id="C1002",
            session_id="sess_1",
            workflow_type="OVERDUE_BILL_PAYMENT",
            state=terminal_state,
            created_turn_id="turn_1",
            payload={"bill_id": "B1005"},
            updated_at="2025-02-25T12:00:00Z",
        )
        dec_wf = PolicyGuard.check_confirmation_turn_lock(workflow=wf, current_turn_id="turn_2")
        assert not dec_wf.allowed
        assert dec_wf.error_code == "POLICY_VIOLATION"


def test_policy_guard_line_resumption_expired_contract_precedes_overdue_and_fails_closed() -> None:
    ref = date(2026, 9, 1)
    expired_line = LineRecord(
        line_id="L1009",
        customer_id="C1003",
        phone_number="555-123-2009",
        plan_id="P1002",
        status="Suspended",
        data_used_gb=0.0,
        data_refueling_gb=0.0,
        roaming_enabled=False,
        contract_end_date="2026-08-15",
    )
    overdue_bill = BillRecord(
        bill_id="B9001",
        customer_id="C1003",
        period_start="2025-01-01",
        period_end="2025-01-31",
        issue_date="2025-01-05",
        due_date="2025-01-19",
        total_due=65.0,
        status="Overdue",
    )

    # Expired contract must be surfaced first even when an unpaid overdue bill also exists
    dec_both = PolicyGuard.check_line_resumption_eligibility(
        line=expired_line,
        customer_id="C1003",
        unpaid_overdue_bills=[overdue_bill],
        reference_date=ref,
        customer_account_status="Active",
        disputed_bills=[],
    )
    assert not dec_both.allowed
    assert dec_both.error_code == "POLICY_VIOLATION"
    assert "contract ended" in (dec_both.message or "").lower()
    assert "B9001" in (dec_both.message or "")

    # Malformed contract_end_date returns POLICY_VIOLATION rather than raising ValueError
    bad_date_line = expired_line.model_copy(update={"contract_end_date": "not-a-date"})
    dec_bad_date = PolicyGuard.check_line_resumption_eligibility(
        line=bad_date_line,
        customer_id="C1003",
        unpaid_overdue_bills=[],
        reference_date=ref,
        customer_account_status="Active",
        disputed_bills=[],
    )
    assert not dec_bad_date.allowed
    assert dec_bad_date.error_code == "POLICY_VIOLATION"
    assert "invalid contract end date" in (dec_bad_date.message or "").lower()

    # Missing/None customer_account_status fails closed instead of silently allowing resumption
    valid_line = expired_line.model_copy(update={"contract_end_date": "2027-01-01"})
    dec_unknown_status = PolicyGuard.check_line_resumption_eligibility(
        line=valid_line,
        customer_id="C1003",
        unpaid_overdue_bills=[],
        reference_date=ref,
        customer_account_status=None,
        disputed_bills=[],
    )
    assert not dec_unknown_status.allowed
    assert dec_unknown_status.error_code == "POLICY_VIOLATION"
    assert "unknown" in (dec_unknown_status.message or "").lower()


def test_policy_guard_catches_dob_passed_in_phone_number() -> None:
    dec = PolicyGuard.check_lookup_verification(
        customer_id=None,
        phone_number="1990-11-22",
        full_name="Sarah Johnson",
        date_of_birth=None,
    )
    assert not dec.allowed
    assert dec.error_code == "INVALID_ARGUMENTS"
    assert "date_of_birth" in (dec.message or "")


def test_lookup_customer_schema_requires_all_slots_and_normalizes_empty_placeholders(db: Database) -> None:
    import json

    from src.agent.tools import ToolContext, ToolRegistry, get_tool_schemas
    from src.retrieval.index import BM25Retriever

    schema = next(t for t in get_tool_schemas() if t["function"]["name"] == "lookup_customer")
    params = schema["function"]["parameters"]
    assert set(params["required"]) == {"customer_id", "phone_number", "full_name", "date_of_birth"}
    assert "date of birth" not in params["properties"]["phone_number"]["description"].lower()

    billing, _, _, bill_repo, workflow_repo, _ = _make_billing_stack(db)
    account_svc = AccountService(CustomerRepository(db), LineRepository(db), bill_repo, workflow_repo)
    registry = ToolRegistry(
        account_service=account_svc,
        billing_service=billing,
        retriever=BM25Retriever([]),
    )

    # Empty strings and placeholder tokens ('null', 'none', 'N/A') normalize cleanly for name + DOB
    ctx1 = ToolContext(session_id="s1", turn_id="t1", trace_id="tr1")
    res_dob = registry.execute(
        "lookup_customer",
        json.dumps(
            {
                "customer_id": "",
                "phone_number": "null",
                "full_name": "Sarah Johnson",
                "date_of_birth": "1990-11-22",
            }
        ),
        ctx1,
    )
    assert res_dob.ok is True
    assert ctx1.customer_id == "C1002"

    # Name-only with empty/placeholder DOB is still rejected by policy
    ctx2 = ToolContext(session_id="s2", turn_id="t2", trace_id="tr2")
    res_name_only = registry.execute(
        "lookup_customer",
        json.dumps(
            {
                "customer_id": "",
                "phone_number": "",
                "full_name": "Sarah Johnson",
                "date_of_birth": "N/A",
            }
        ),
        ctx2,
    )
    assert res_name_only.ok is False
    assert res_name_only.error_code == "POLICY_VIOLATION"
    assert ctx2.customer_id is None


def test_settings_reference_date_today_and_prompt_injection(db: Database) -> None:
    from src.agent.prompts import build_system_prompt
    from src.config import Settings

    s_today = Settings(REFERENCE_DATE="today", LLM_MODE="mock")
    assert s_today.reference_date == date.today()
    assert s_today.reference_date_mode == "system"

    s_fixed = Settings(REFERENCE_DATE="2026-09-01", LLM_MODE="mock")
    assert s_fixed.reference_date == date(2026, 9, 1)
    assert s_fixed.reference_date_mode == "fixed"

    prompt = build_system_prompt(date(2026, 9, 1))
    assert "Current system date: 2026-09-01" in prompt

    billing, _, _, _, _, _ = _make_billing_stack(db, reference_date=date(2025, 2, 25))
    assert billing.clock_mode == "fixed"
    assert billing.reference_date == date(2025, 2, 25)
    assert billing.configure_clock(mode="system") == date.today()
    assert billing.clock_mode == "system"
    assert billing.configure_clock(reference_date=date(2025, 8, 1), mode="fixed") == date(2025, 8, 1)
    assert billing.clock_mode == "fixed"
