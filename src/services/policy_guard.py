"""Deterministic business policy invariants from data/main_policy.md."""

from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel

from src.db.repositories import BillRecord, LineRecord, PaymentMethod, WorkflowStateRecord

# Locked Title Case domain statuses from data/db.toml
ACCOUNT_STATUS_ACTIVE = "Active"
BILL_STATUS_OVERDUE = "Overdue"
BILL_STATUS_AWAITING = "Awaiting Payment"
BILL_STATUS_PAID = "Paid"
LINE_STATUS_ACTIVE = "Active"
LINE_STATUS_SUSPENDED = "Suspended"
CONFIRMABLE_WORKFLOW_STATES = ("AWAITING_CONFIRMATION", "FAILED_RETRYABLE", "PROCESSING")


def _parse_expiration_date(expiration_date: str) -> tuple[int, int] | None:
    """Parse strict MM/YYYY expiration date into (year, month), or None if malformed."""
    parts = expiration_date.strip().split("/")
    if len(parts) != 2:
        return None
    month_str, year_str = parts[0].strip(), parts[1].strip()
    if not (month_str.isdigit() and year_str.isdigit()) or len(year_str) != 4:
        return None
    exp_month = int(month_str)
    exp_year = int(year_str)
    if not (1 <= exp_month <= 12):
        return None
    return (exp_year, exp_month)


def _is_payment_method_expired(expiration_date: str, reference_date: date) -> bool:
    """Return True if MM/YYYY expiration date is malformed (fail-closed) or before reference_date's month."""
    parsed = _parse_expiration_date(expiration_date)
    if parsed is None:
        return True
    return parsed < (reference_date.year, reference_date.month)


def _normalize_last4(raw: str) -> str:
    digits = "".join(ch for ch in raw if ch.isdigit())
    return digits[-4:] if len(digits) >= 4 else digits


class PolicyDecision(BaseModel):
    """Result of a deterministic policy guard evaluation."""

    allowed: bool
    error_code: str | None = None
    message: str | None = None


class PolicyGuard:
    """Enforces hard telecom support policies in code (never delegated solely to prompts)."""

    @staticmethod
    def check_lookup_verification(
        *,
        customer_id: str | None,
        phone_number: str | None,
        full_name: str | None,
        date_of_birth: str | None,
    ) -> PolicyDecision:
        if customer_id and customer_id.strip():
            return PolicyDecision(allowed=True)
        if phone_number and phone_number.strip():
            # Catch a common LLM parameter mix-up (passing YYYY-MM-DD DOB in phone_number)
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", phone_number.strip()):
                return PolicyDecision(
                    allowed=False,
                    error_code="INVALID_ARGUMENTS",
                    message=(
                        f"'{phone_number.strip()}' looks like a date of birth (YYYY-MM-DD), "
                        "not a phone number. Pass it in the 'date_of_birth' parameter together "
                        "with 'full_name'."
                    ),
                )
            return PolicyDecision(allowed=True)
        if full_name and full_name.strip():
            if date_of_birth and date_of_birth.strip():
                return PolicyDecision(allowed=True)
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message=(
                    "For name-based lookup, date of birth is required for verification. "
                    "Please provide the customer's date of birth (YYYY-MM-DD), customer ID, "
                    "or phone number."
                ),
            )
        return PolicyDecision(
            allowed=False,
            error_code="POLICY_VIOLATION",
            message=(
                "Please provide a customer ID, phone number, or full name together with "
                "date of birth to verify the account."
            ),
        )

    @staticmethod
    def check_payment_request_eligibility(
        *,
        bill: BillRecord | None,
        customer_id: str,
        existing_awaiting_bill: BillRecord | None,
    ) -> PolicyDecision:
        if bill is None:
            return PolicyDecision(
                allowed=False,
                error_code="NOT_FOUND",
                message="The specified bill was not found.",
            )
        if bill.customer_id != customer_id:
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message="You are not authorized to access or pay a bill belonging to another customer.",
            )
        if bill.status == BILL_STATUS_AWAITING:
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message=(
                    f"Bill {bill.bill_id} is already in '{BILL_STATUS_AWAITING}' status. "
                    "Complete or cancel the existing payment request instead of creating a duplicate."
                ),
            )
        if bill.status != BILL_STATUS_OVERDUE:
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message=(
                    f"Bill {bill.bill_id} has status '{bill.status}'. Only bills with status "
                    f"'{BILL_STATUS_OVERDUE}' are eligible for an overdue payment request."
                ),
            )
        if bill.total_due <= 0:
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message=(
                    f"Bill {bill.bill_id} has total amount due ${bill.total_due:.2f} and does not "
                    "require a payment."
                ),
            )
        if existing_awaiting_bill is not None and existing_awaiting_bill.bill_id != bill.bill_id:
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message=(
                    f"Customer already has bill {existing_awaiting_bill.bill_id} in "
                    f"'{BILL_STATUS_AWAITING}' status. Policy allows at most one bill in "
                    f"'{BILL_STATUS_AWAITING}' status at a time."
                ),
            )
        return PolicyDecision(allowed=True)

    @staticmethod
    def select_and_validate_payment_method(
        *,
        payment_methods: list[PaymentMethod],
        requested_last4: str | None,
        reference_date: date,
    ) -> tuple[PolicyDecision, PaymentMethod | None]:
        """Validate payment method availability, expiry, and optional last-4 selection."""
        if not payment_methods:
            return (
                PolicyDecision(
                    allowed=False,
                    error_code="POLICY_VIOLATION",
                    message=(
                        "No payment method is on file for this account. "
                        "Transfer the customer to a human agent to add a payment method before paying."
                    ),
                ),
                None,
            )

        if requested_last4 and requested_last4.strip():
            available = ", ".join(
                f"{pm.method_type} ****{pm.account_number_last_4}" for pm in payment_methods
            )
            target = _normalize_last4(requested_last4)
            if len(target) != 4:
                return (
                    PolicyDecision(
                        allowed=False,
                        error_code="POLICY_VIOLATION",
                        message=(
                            f"Invalid payment method last-4 digits '{requested_last4}'. "
                            f"Available payment methods: {available}."
                        ),
                    ),
                    None,
                )
            matches = [
                pm for pm in payment_methods if _normalize_last4(pm.account_number_last_4) == target
            ]
            if not matches:
                return (
                    PolicyDecision(
                        allowed=False,
                        error_code="POLICY_VIOLATION",
                        message=(
                            f"No payment method ending in '{requested_last4}' was found on file. "
                            f"Available payment methods: {available}."
                        ),
                    ),
                    None,
                )
            valid_match = next(
                (pm for pm in matches if not _is_payment_method_expired(pm.expiration_date, reference_date)),
                None,
            )
            if valid_match is not None:
                return PolicyDecision(allowed=True), valid_match

            matched = matches[0]
            other_valid = [
                f"{pm.method_type} ****{pm.account_number_last_4}"
                for pm in payment_methods
                if pm not in matches and not _is_payment_method_expired(pm.expiration_date, reference_date)
            ]
            alt = f" You can use: {', '.join(other_valid)}." if other_valid else ""
            if _parse_expiration_date(matched.expiration_date) is None:
                reason = f"has an invalid expiration date '{matched.expiration_date}'"
            else:
                reason = f"expired on {matched.expiration_date}"
            return (
                PolicyDecision(
                    allowed=False,
                    error_code="POLICY_VIOLATION",
                    message=(
                        f"Your {matched.method_type} ending in {matched.account_number_last_4} "
                        f"{reason}.{alt}"
                    ),
                ),
                None,
            )

        valid_methods = [
            pm for pm in payment_methods if not _is_payment_method_expired(pm.expiration_date, reference_date)
        ]
        if not valid_methods:
            expired_list = ", ".join(
                f"{pm.method_type} ****{pm.account_number_last_4} (exp {pm.expiration_date})"
                for pm in payment_methods
            )
            return (
                PolicyDecision(
                    allowed=False,
                    error_code="POLICY_VIOLATION",
                    message=(
                        f"All payment methods on file are expired or have invalid expiration dates "
                        f"({expired_list}). Transfer the customer to a human agent to update billing details."
                    ),
                ),
                None,
            )
        return PolicyDecision(allowed=True), valid_methods[0]

    @staticmethod
    def check_confirmation_turn_lock(
        *,
        workflow: WorkflowStateRecord,
        current_turn_id: str,
    ) -> PolicyDecision:
        if workflow.state not in CONFIRMABLE_WORKFLOW_STATES:
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message=(
                    f"Payment workflow {workflow.workflow_id} is in state '{workflow.state}' "
                    "and cannot be confirmed."
                ),
            )
        if workflow.created_turn_id == current_turn_id:
            return PolicyDecision(
                allowed=False,
                error_code="CONFIRMATION_REQUIRED",
                message=(
                    "Payment cannot be confirmed in the same turn it was initiated. "
                    "Present the bill ID, total amount due, and due date to the customer and "
                    "wait for explicit confirmation in a subsequent turn."
                ),
            )
        return PolicyDecision(allowed=True)

    @staticmethod
    def check_line_resumption_eligibility(
        *,
        line: LineRecord | None,
        customer_id: str,
        unpaid_overdue_bills: list[BillRecord],
        reference_date: date,
        customer_account_status: str | None,
        disputed_bills: list[BillRecord],
    ) -> PolicyDecision:
        if line is None:
            return PolicyDecision(
                allowed=False,
                error_code="NOT_FOUND",
                message="The specified line was not found.",
            )
        if line.customer_id != customer_id:
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message="You are not authorized to modify a line belonging to another customer.",
            )
        if line.status != LINE_STATUS_SUSPENDED:
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message=(
                    f"Line {line.line_id} has status '{line.status}' and is not suspended."
                ),
            )
        try:
            contract_end = date.fromisoformat(line.contract_end_date)
        except (TypeError, ValueError):
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message=(
                    f"Line {line.line_id} has an invalid contract end date "
                    f"('{line.contract_end_date}') and cannot be resumed automatically. "
                    "Transfer the customer to a human agent."
                ),
            )
        # Check contract expiry before overdue bills so customers are never misled into paying
        # expecting automatic resumption when their contract is already expired.
        if contract_end < reference_date:
            overdue_note = ""
            if unpaid_overdue_bills:
                bill_ids = ", ".join(b.bill_id for b in unpaid_overdue_bills)
                overdue_note = (
                    f" (Unpaid overdue bill(s) also remain: {bill_ids}; however, policy prohibits "
                    "resuming an expired-contract line even after overdue bills are paid.)"
                )
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message=(
                    f"Line {line.line_id} cannot be resumed because its contract ended on "
                    f"{line.contract_end_date} (before {reference_date.isoformat()}).{overdue_note} "
                    "Transfer the customer to a human agent for expired-contract assistance."
                ),
            )
        if unpaid_overdue_bills:
            bill_ids = ", ".join(b.bill_id for b in unpaid_overdue_bills)
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message=(
                    f"Line {line.line_id} cannot be resumed until all overdue bills are paid "
                    f"(remaining: {bill_ids})."
                ),
            )
        if customer_account_status != ACCOUNT_STATUS_ACTIVE:
            status_desc = f"'{customer_account_status}'" if customer_account_status else "unknown"
            dispute_note = ""
            if disputed_bills:
                dispute_ids = ", ".join(b.bill_id for b in disputed_bills)
                dispute_note = f" and has disputed bill(s): {dispute_ids}"
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message=(
                    f"Line {line.line_id} cannot be resumed automatically because the customer account "
                    f"status is {status_desc}{dispute_note}. "
                    "Transfer the customer to a human agent to review account suspension."
                ),
            )
        if disputed_bills:
            dispute_ids = ", ".join(b.bill_id for b in disputed_bills)
            return PolicyDecision(
                allowed=False,
                error_code="POLICY_VIOLATION",
                message=(
                    f"Line {line.line_id} cannot be resumed automatically while bill(s) {dispute_ids} "
                    "are in 'Disputed' status. Transfer the customer to a human agent."
                ),
            )
        return PolicyDecision(allowed=True)
