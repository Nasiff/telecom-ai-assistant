"""Two-phase overdue bill payment state machine, reconciliation, and line resumption."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import date
from typing import Any, Literal

from src.db.repositories import (
    BillRepository,
    CustomerRepository,
    Database,
    LineRepository,
    PaymentAttemptRepository,
    WorkflowRepository,
)
from src.services.payment_gateway import (
    CircuitBreakerOpenError,
    CircuitState,
    PaymentGateway,
    PaymentGatewayError,
    PaymentGatewayTimeoutError,
)
from src.services.policy_guard import (
    BILL_STATUS_AWAITING,
    BILL_STATUS_OVERDUE,
    BILL_STATUS_PAID,
    LINE_STATUS_ACTIVE,
    PolicyGuard,
)


class BillingService:
    """Owns local bill/workflow mutations, payment confirmation locks, and line resumption."""

    def __init__(
        self,
        db: Database,
        bill_repo: BillRepository,
        line_repo: LineRepository,
        workflow_repo: WorkflowRepository,
        attempt_repo: PaymentAttemptRepository,
        payment_gateway: PaymentGateway,
        reference_date: date,
        customer_repo: CustomerRepository | None = None,
        clock_mode: Literal["fixed", "system"] = "fixed",
    ) -> None:
        self.db = db
        self.bill_repo = bill_repo
        self.line_repo = line_repo
        self.workflow_repo = workflow_repo
        self.attempt_repo = attempt_repo
        self.payment_gateway = payment_gateway
        self._reference_date = reference_date
        self._clock_mode: Literal["fixed", "system"] = clock_mode
        self.customer_repo = customer_repo or CustomerRepository(db)

    @property
    def reference_date(self) -> date:
        """Active reference date (live system date when clock_mode='system')."""
        if self._clock_mode == "system":
            return date.today()
        return self._reference_date

    @reference_date.setter
    def reference_date(self, value: date) -> None:
        self._reference_date = value
        self._clock_mode = "fixed"

    @property
    def clock_mode(self) -> Literal["fixed", "system"]:
        return self._clock_mode

    def configure_clock(
        self,
        *,
        reference_date: date | None = None,
        mode: Literal["fixed", "system"] = "fixed",
    ) -> date:
        """Update the runtime clock to a fixed date or the live system date."""
        if mode == "system":
            self._clock_mode = "system"
            self._reference_date = date.today()
        else:
            if reference_date is not None:
                self._reference_date = reference_date
            self._clock_mode = "fixed"
        return self.reference_date

    @staticmethod
    def _serialize_payment_method(pm: Any) -> dict[str, str]:
        return {
            "method_type": pm.method_type,
            "masked_account": f"****{pm.account_number_last_4}",
            "last_4": pm.account_number_last_4,
            "expiration_date": pm.expiration_date,
        }

    def send_payment_request(
        self,
        *,
        customer_id: str,
        bill_id: str,
        session_id: str,
        turn_id: str,
        payment_method_last4: str | None = None,
    ) -> tuple[bool, dict[str, Any], str | None, str | None]:
        """Phase 1: validate overdue eligibility & payment method, lock bill, create workflow."""
        customer = self.customer_repo.get_by_id(customer_id)
        try:
            with self.db.begin_immediate() as conn:
                bill = self.bill_repo.get_by_id(bill_id, conn=conn)
                existing_awaiting = self.bill_repo.get_awaiting_payment_for_customer(
                    customer_id, conn=conn
                )
                decision = PolicyGuard.check_payment_request_eligibility(
                    bill=bill,
                    customer_id=customer_id,
                    existing_awaiting_bill=existing_awaiting,
                )
                if not decision.allowed:
                    extra: dict[str, Any] = {}
                    active_wf = self.workflow_repo.get_active_for_customer(customer_id, conn=conn)
                    if active_wf is not None:
                        extra["active_workflow"] = active_wf.model_dump()
                    return False, extra, decision.error_code, decision.message

                pm_decision, selected_pm = PolicyGuard.select_and_validate_payment_method(
                    payment_methods=customer.payment_methods if customer else [],
                    requested_last4=payment_method_last4,
                    reference_date=self.reference_date,
                )
                if not pm_decision.allowed or selected_pm is None:
                    return False, {}, pm_decision.error_code, pm_decision.message

                assert bill is not None
                pm_payload = self._serialize_payment_method(selected_pm)
                available_pms = [
                    self._serialize_payment_method(pm)
                    for pm in (customer.payment_methods if customer else [])
                ]
                workflow_id = f"wf_{uuid.uuid4().hex[:12]}"
                idempotency_key = f"pay:{customer_id}:{bill.bill_id}:{workflow_id}"
                payload = {
                    "bill_id": bill.bill_id,
                    "amount_due": bill.total_due,
                    "due_date": bill.due_date,
                    "idempotency_key": idempotency_key,
                    "payment_method": pm_payload,
                    "available_payment_methods": available_pms,
                }

                # Enforced by both PolicyGuard above and SQLite uq_one_awaiting_bill index
                self.bill_repo.update_status(bill.bill_id, BILL_STATUS_AWAITING, conn=conn)
                wf = self.workflow_repo.create(
                    workflow_id=workflow_id,
                    customer_id=customer_id,
                    session_id=session_id,
                    workflow_type="OVERDUE_BILL_PAYMENT",
                    state="AWAITING_CONFIRMATION",
                    created_turn_id=turn_id,
                    payload=payload,
                    conn=conn,
                )
        except sqlite3.IntegrityError:
            return (
                False,
                {},
                "POLICY_VIOLATION",
                "Database constraint violated: a customer may have at most one bill in 'Awaiting Payment' status.",
            )

        return (
            True,
            {
                "workflow_id": wf.workflow_id,
                "workflow_state": wf.state,
                "bill_id": bill.bill_id,
                "total_due": bill.total_due,
                "due_date": bill.due_date,
                "bill_status": BILL_STATUS_AWAITING,
                "payment_method": pm_payload,
                "available_payment_methods": available_pms,
                "confirmation_required": True,
                "next_step": (
                    "Inform the customer of the bill ID, total amount due, due date, and "
                    f"payment method ({pm_payload['method_type']} {pm_payload['masked_account']}), "
                    "and wait for explicit confirmation in a subsequent turn before calling "
                    "confirm_and_make_payment."
                ),
            },
            None,
            None,
        )

    def cancel_payment_request(
        self,
        *,
        customer_id: str,
        bill_id: str,
    ) -> tuple[bool, dict[str, Any], str | None, str | None]:
        """Cancel an active pending payment request safely after verifying no external charge committed."""
        with self.db.begin_immediate() as conn:
            bill = self.bill_repo.get_by_id(bill_id, conn=conn)
            if bill is None:
                return False, {}, "NOT_FOUND", f"Bill {bill_id} was not found."
            if bill.customer_id != customer_id:
                return (
                    False,
                    {},
                    "POLICY_VIOLATION",
                    "You are not authorized to cancel a payment request for another customer.",
                )

            wf = self.workflow_repo.get_active_for_customer(customer_id, conn=conn)
            if wf is None or wf.payload.get("bill_id") != bill.bill_id:
                return (
                    False,
                    {},
                    "POLICY_VIOLATION",
                    f"No active payment request exists for bill {bill.bill_id}.",
                )

            idempotency_key = str(wf.payload.get("idempotency_key", ""))
            prior_attempt = (
                self.attempt_repo.get_by_idempotency_key(idempotency_key, conn=conn)
                if idempotency_key
                else None
            )
            needs_gateway_reconciliation = (
                wf.state in ("PROCESSING", "FAILED_RETRYABLE") or prior_attempt is not None
            )

        # If a charge attempt may have reached the payment processor, verify remote ledger status
        # OUTSIDE the SQLite lock before reverting the bill to Overdue (prevents double-charges).
        if needs_gateway_reconciliation and idempotency_key:
            try:
                existing_receipt = self.payment_gateway.lookup_receipt(
                    idempotency_key=idempotency_key
                )
            except PaymentGatewayError as exc:
                return (
                    False,
                    {
                        "workflow_id": wf.workflow_id,
                        "workflow_state": wf.state,
                        "bill_id": bill.bill_id,
                        "bill_status": bill.status,
                        "circuit_state": self.payment_gateway.circuit_state.value,
                        "gateway_error_code": exc.error_code,
                    },
                    "SERVICE_UNAVAILABLE",
                    (
                        "Cannot safely cancel this payment request right now because the payment "
                        "processor is unreachable and we must verify whether your previous charge "
                        "attempt succeeded before reopening the bill. Please try again shortly."
                    ),
                )

            if existing_receipt is not None:
                # Split-brain reconciliation: external gateway already charged this idempotency key!
                with self.db.begin_immediate() as conn:
                    self.bill_repo.update_status(bill.bill_id, BILL_STATUS_PAID, conn=conn)
                    self.attempt_repo.upsert_attempt(
                        idempotency_key=idempotency_key,
                        customer_id=customer_id,
                        bill_id=bill.bill_id,
                        amount=float(bill.total_due),
                        status="SUCCEEDED",
                        gateway_receipt_id=existing_receipt.receipt_id,
                        error_code=None,
                        conn=conn,
                    )
                    updated_payload = {
                        **wf.payload,
                        "receipt_id": existing_receipt.receipt_id,
                        "replayed": True,
                        "reconciled_during_cancel": True,
                    }
                    self.workflow_repo.update_state(
                        wf.workflow_id,
                        "COMPLETED",
                        payload=updated_payload,
                        conn=conn,
                    )
                verified_paid = self._verify_bill_paid(bill.bill_id)
                return (
                    False,
                    {
                        "workflow_id": wf.workflow_id,
                        "workflow_state": "COMPLETED",
                        "bill_id": bill.bill_id,
                        "bill_status": BILL_STATUS_PAID,
                        "verified_paid": verified_paid,
                        "receipt_id": existing_receipt.receipt_id,
                        "reconciled_already_paid": True,
                    },
                    "POLICY_VIOLATION",
                    (
                        f"Bill {bill.bill_id} cannot be cancelled because the payment processor "
                        f"had already completed your charge (receipt {existing_receipt.receipt_id}). "
                        "We have reconciled your account and marked the bill as Paid so you will "
                        "not be double-charged."
                    ),
                )

        with self.db.begin_immediate() as conn:
            self.bill_repo.update_status(bill.bill_id, BILL_STATUS_OVERDUE, conn=conn)
            self.workflow_repo.update_state(wf.workflow_id, "CANCELLED", conn=conn)

        return (
            True,
            {
                "workflow_id": wf.workflow_id,
                "workflow_state": "CANCELLED",
                "bill_id": bill.bill_id,
                "bill_status": BILL_STATUS_OVERDUE,
            },
            None,
            None,
        )

    def confirm_and_make_payment(
        self,
        *,
        customer_id: str,
        bill_id: str,
        session_id: str,
        turn_id: str,
        payment_method_last4: str | None = None,
    ) -> tuple[bool, dict[str, Any], str | None, str | None]:
        """Phase 2: enforce turn-separated confirmation, charge gateway, reconcile & verify."""
        customer = self.customer_repo.get_by_id(customer_id)
        selected_pm_payload: dict[str, str] | None = None
        with self.db.begin_immediate() as conn:
            bill = self.bill_repo.get_by_id(bill_id, conn=conn)
            if bill is None:
                return False, {}, "NOT_FOUND", f"Bill {bill_id} was not found."
            if bill.customer_id != customer_id:
                return (
                    False,
                    {},
                    "POLICY_VIOLATION",
                    "You are not authorized to confirm payment for another customer's bill.",
                )
            if bill.status == BILL_STATUS_PAID:
                # If proactive split-brain reconciliation already settled this exact bill on the
                # current turn, return the idempotent reconciled receipt cleanly.
                recent_wfs = self.workflow_repo.list_by_customer(customer_id)
                reconciled_wf = next(
                    (
                        w
                        for w in recent_wfs
                        if w.state == "COMPLETED"
                        and w.payload.get("bill_id") == bill.bill_id
                        and w.payload.get("reconciled_turn_id") == turn_id
                    ),
                    None,
                )
                if reconciled_wf is not None:
                    return (
                        True,
                        {
                            "workflow_id": reconciled_wf.workflow_id,
                            "workflow_state": "COMPLETED",
                            "bill_id": bill.bill_id,
                            "amount_paid": float(bill.total_due),
                            "bill_status": BILL_STATUS_PAID,
                            "verified_paid": True,
                            "receipt_id": reconciled_wf.payload.get("receipt_id"),
                            "payment_method": reconciled_wf.payload.get("payment_method"),
                            "replayed_idempotent_receipt": True,
                            "reconciled_on_return": True,
                            "retry_count": 0,
                            "circuit_state": self.payment_gateway.circuit_state.value,
                        },
                        None,
                        None,
                    )
                return (
                    False,
                    {"bill_id": bill.bill_id, "bill_status": BILL_STATUS_PAID},
                    "POLICY_VIOLATION",
                    f"Bill {bill.bill_id} is already paid.",
                )

            wf = self.workflow_repo.get_active_for_customer(customer_id, conn=conn)
            if wf is None or wf.payload.get("bill_id") != bill.bill_id:
                return (
                    False,
                    {},
                    "POLICY_VIOLATION",
                    f"No active payment request found for bill {bill.bill_id}. "
                    "Call send_payment_request first.",
                )

            if bill.status != BILL_STATUS_AWAITING:
                return (
                    False,
                    {},
                    "POLICY_VIOLATION",
                    f"Bill {bill.bill_id} must be in '{BILL_STATUS_AWAITING}' status to confirm payment.",
                )

            # Hard code-enforced same-turn confirmation lock
            turn_decision = PolicyGuard.check_confirmation_turn_lock(
                workflow=wf, current_turn_id=turn_id
            )
            if not turn_decision.allowed:
                return (
                    False,
                    {
                        "workflow_id": wf.workflow_id,
                        "workflow_state": wf.state,
                        "bill_id": bill.bill_id,
                        "total_due": bill.total_due,
                        "due_date": bill.due_date,
                        "payment_method": wf.payload.get("payment_method"),
                    },
                    turn_decision.error_code,
                    turn_decision.message,
                )

            # Validate requested or previously selected payment method
            existing_pm = wf.payload.get("payment_method")
            effective_last4 = (
                payment_method_last4
                if payment_method_last4 and payment_method_last4.strip()
                else (existing_pm.get("last_4") if isinstance(existing_pm, dict) else None)
            )
            pm_decision, selected_pm = PolicyGuard.select_and_validate_payment_method(
                payment_methods=customer.payment_methods if customer else [],
                requested_last4=effective_last4,
                reference_date=self.reference_date,
            )
            if not pm_decision.allowed or selected_pm is None:
                return False, {}, pm_decision.error_code, pm_decision.message

            selected_pm_payload = self._serialize_payment_method(selected_pm)
            idempotency_key = str(wf.payload["idempotency_key"])
            amount = float(bill.total_due)
            processing_payload = {**wf.payload, "payment_method": selected_pm_payload}

            self.workflow_repo.update_state(
                wf.workflow_id,
                "PROCESSING",
                session_id=session_id,
                payload=processing_payload,
                conn=conn,
            )
            self.attempt_repo.upsert_attempt(
                idempotency_key=idempotency_key,
                customer_id=customer_id,
                bill_id=bill.bill_id,
                amount=amount,
                status="PROCESSING",
                conn=conn,
            )

        # Call external payment gateway OUTSIDE the SQLite write lock
        try:
            receipt = self.payment_gateway.charge(
                idempotency_key=idempotency_key,
                customer_id=customer_id,
                bill_id=bill.bill_id,
                amount=amount,
            )
        except PaymentGatewayError as exc:
            # Keep bill in 'Awaiting Payment' and preserve exact idempotency_key for safe retry
            with self.db.begin_immediate() as conn:
                self.workflow_repo.update_state(
                    wf.workflow_id, "FAILED_RETRYABLE", session_id=session_id, conn=conn
                )
                self.attempt_repo.upsert_attempt(
                    idempotency_key=idempotency_key,
                    customer_id=customer_id,
                    bill_id=bill.bill_id,
                    amount=amount,
                    status="FAILED_TRANSIENT",
                    error_code=exc.error_code,
                    conn=conn,
                )

            if isinstance(exc, PaymentGatewayTimeoutError):
                user_msg = (
                    "The payment processor timed out before confirming your receipt. "
                    "Your payment request for this bill is safely preserved—please retry "
                    "shortly and we will reconcile using the same idempotency key without "
                    "double charging you."
                )
            elif isinstance(exc, CircuitBreakerOpenError):
                user_msg = (
                    "The payment service is temporarily paused after repeated errors. "
                    "Your pending payment request is saved; please try confirming again shortly."
                )
            else:
                user_msg = (
                    "The payment service is temporarily unavailable. Your pending payment "
                    "request is saved and can be retried once service recovers."
                )

            return (
                False,
                {
                    "workflow_id": wf.workflow_id,
                    "workflow_state": "FAILED_RETRYABLE",
                    "bill_id": bill.bill_id,
                    "bill_status": BILL_STATUS_AWAITING,
                    "idempotency_key": idempotency_key,
                    "retry_count": exc.retries,
                    "circuit_state": self.payment_gateway.circuit_state.value,
                    "gateway_error_code": exc.error_code,
                },
                "SERVICE_UNAVAILABLE",
                user_msg,
            )

        # Validate receipt matches exact idempotency key before reconciling locally
        if receipt.idempotency_key != idempotency_key:
            return (
                False,
                {},
                "SERVICE_UNAVAILABLE",
                "Payment gateway returned a mismatched idempotency receipt.",
            )

        with self.db.begin_immediate() as conn:
            self.bill_repo.update_status(bill.bill_id, BILL_STATUS_PAID, conn=conn)
            self.attempt_repo.upsert_attempt(
                idempotency_key=idempotency_key,
                customer_id=customer_id,
                bill_id=bill.bill_id,
                amount=amount,
                status="SUCCEEDED",
                gateway_receipt_id=receipt.receipt_id,
                error_code=None,
                conn=conn,
            )
            updated_payload = {
                **wf.payload,
                "payment_method": selected_pm_payload or wf.payload.get("payment_method"),
                "receipt_id": receipt.receipt_id,
                "replayed": receipt.replayed,
            }
            self.workflow_repo.update_state(
                wf.workflow_id,
                "COMPLETED",
                session_id=session_id,
                payload=updated_payload,
                conn=conn,
            )

        # Mandatory internal post-payment verification (never exposed as an LLM tool)
        verified_paid = self._verify_bill_paid(bill.bill_id)
        if not verified_paid:
            return (
                False,
                {"bill_id": bill.bill_id, "receipt_id": receipt.receipt_id},
                "SERVICE_UNAVAILABLE",
                "Payment was recorded but post-payment status verification failed.",
            )

        return (
            True,
            {
                "workflow_id": wf.workflow_id,
                "workflow_state": "COMPLETED",
                "bill_id": bill.bill_id,
                "amount_paid": amount,
                "bill_status": BILL_STATUS_PAID,
                "verified_paid": True,
                "receipt_id": receipt.receipt_id,
                "payment_method": selected_pm_payload or wf.payload.get("payment_method"),
                "replayed_idempotent_receipt": receipt.replayed,
                "retry_count": max(0, receipt.attempts - 1),
                "circuit_state": self.payment_gateway.circuit_state.value,
            },
            None,
            None,
        )

    def reconcile_pending_workflows(
        self,
        customer_id: str,
        *,
        session_id: str | None = None,
        turn_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Proactively reconcile FAILED_RETRYABLE/PROCESSING workflows whose charge already committed.

        Runs safely on customer return without disturbing circuit-breaker failure counts.
        """
        if self.payment_gateway.circuit_state == CircuitState.OPEN:
            return []

        active_wfs = self.workflow_repo.list_active_for_customer(customer_id)
        reconciled: list[dict[str, Any]] = []
        for wf in active_wfs:
            if wf.state not in ("FAILED_RETRYABLE", "PROCESSING"):
                continue
            idempotency_key = str(wf.payload.get("idempotency_key", ""))
            bill_id = str(wf.payload.get("bill_id", ""))
            if not idempotency_key or not bill_id:
                continue

            try:
                existing_receipt = self.payment_gateway.lookup_receipt(
                    idempotency_key=idempotency_key,
                    record_circuit=False,
                )
            except PaymentGatewayError:
                continue

            if existing_receipt is None:
                continue

            with self.db.begin_immediate() as conn:
                bill = self.bill_repo.get_by_id(bill_id, conn=conn)
                if bill is None or bill.customer_id != customer_id:
                    continue
                amount = float(bill.total_due)
                self.bill_repo.update_status(bill.bill_id, BILL_STATUS_PAID, conn=conn)
                self.attempt_repo.upsert_attempt(
                    idempotency_key=idempotency_key,
                    customer_id=customer_id,
                    bill_id=bill.bill_id,
                    amount=amount,
                    status="SUCCEEDED",
                    gateway_receipt_id=existing_receipt.receipt_id,
                    error_code=None,
                    conn=conn,
                )
                updated_payload = {
                    **wf.payload,
                    "receipt_id": existing_receipt.receipt_id,
                    "replayed": True,
                    "reconciled_on_return": True,
                    "reconciled_turn_id": turn_id,
                }
                self.workflow_repo.update_state(
                    wf.workflow_id,
                    "COMPLETED",
                    session_id=session_id or wf.session_id,
                    payload=updated_payload,
                    conn=conn,
                )

            verified_paid = self._verify_bill_paid(bill_id)
            reconciled.append(
                {
                    "workflow_id": wf.workflow_id,
                    "bill_id": bill_id,
                    "amount_paid": float(wf.payload.get("amount_due", existing_receipt.amount)),
                    "receipt_id": existing_receipt.receipt_id,
                    "payment_method": wf.payload.get("payment_method"),
                    "bill_status": BILL_STATUS_PAID,
                    "verified_paid": verified_paid,
                    "reconciled_on_return": True,
                }
            )
        return reconciled

    def _verify_bill_paid(self, bill_id: str) -> bool:
        """Internal post-condition re-query verifying persisted bill status is 'Paid'."""
        fresh_bill = self.bill_repo.get_by_id(bill_id)
        return fresh_bill is not None and fresh_bill.status == BILL_STATUS_PAID

    def resume_line(
        self,
        *,
        customer_id: str,
        line_id: str,
    ) -> tuple[bool, dict[str, Any], str | None, str | None]:
        """Resume a suspended line if all overdue bills are paid, contract is valid, and account is Active."""
        customer = self.customer_repo.get_by_id(customer_id)
        with self.db.begin_immediate() as conn:
            line = self.line_repo.get_by_id(line_id, conn=conn)
            unpaid_overdue = self.bill_repo.list_unpaid_overdue_for_customer(
                customer_id, conn=conn
            )
            disputed_bills = self.bill_repo.list_disputed_for_customer(
                customer_id, conn=conn
            )
            decision = PolicyGuard.check_line_resumption_eligibility(
                line=line,
                customer_id=customer_id,
                unpaid_overdue_bills=unpaid_overdue,
                reference_date=self.reference_date,
                customer_account_status=customer.account_status if customer else None,
                disputed_bills=disputed_bills,
            )
            if not decision.allowed:
                return False, {}, decision.error_code, decision.message

            assert line is not None
            self.line_repo.set_status(
                line.line_id,
                LINE_STATUS_ACTIVE,
                clear_suspension_date=True,
                conn=conn,
            )

        return (
            True,
            {
                "line_id": line.line_id,
                "phone_number": line.phone_number,
                "status": LINE_STATUS_ACTIVE,
                "action_required": "REBOOT_DEVICE",
                "customer_instruction": (
                    "Your line has been resumed. Please reboot your device now to restore "
                    "cellular service."
                ),
            },
            None,
            None,
        )
