"""Read-only account inquiry service with verification enforcement and PII masking."""

from __future__ import annotations

from typing import Any

from src.db.repositories import (
    BillRepository,
    CustomerRecord,
    CustomerRepository,
    LineRecord,
    LineRepository,
    PlanRepository,
    WorkflowRepository,
    _normalize_phone,
)
from src.services.policy_guard import PolicyGuard


def _serialize_customer(customer: CustomerRecord) -> dict[str, Any]:
    return {
        "customer_id": customer.customer_id,
        "full_name": customer.full_name,
        "email": customer.email,
        "phone_number": customer.phone_number,
        "account_status": customer.account_status,
        "address": customer.address.model_dump(),
        "created_at": customer.created_at,
        "last_extension_date": customer.last_extension_date,
        "goodwill_credit_used_this_year": customer.goodwill_credit_used_this_year,
        "payment_methods": [
            {
                "method_type": pm.method_type,
                "masked_account": f"****{pm.account_number_last_4}",
                "expiration_date": pm.expiration_date,
            }
            for pm in customer.payment_methods
        ],
    }


def _serialize_line(line: LineRecord) -> dict[str, Any]:
    data_limit = line.plan.data_limit_gb if line.plan else 0.0
    effective_limit = data_limit + line.data_refueling_gb
    return {
        "line_id": line.line_id,
        "phone_number": line.phone_number,
        "status": line.status,
        "data_used_gb": line.data_used_gb,
        "data_limit_gb": data_limit,
        "data_refueling_gb": line.data_refueling_gb,
        "effective_data_limit_gb": effective_limit,
        "data_remaining_gb": round(max(0.0, effective_limit - line.data_used_gb), 2),
        "data_limit_exceeded": line.data_used_gb >= effective_limit and effective_limit > 0,
        "roaming_enabled": line.roaming_enabled,
        "contract_end_date": line.contract_end_date,
        "last_plan_change_date": line.last_plan_change_date,
        "last_sim_replacement_date": line.last_sim_replacement_date,
        "suspension_start_date": line.suspension_start_date,
        "plan": line.plan.model_dump() if line.plan else None,
        "device": line.device.model_dump() if line.device else None,
    }


class AccountService:
    """Provides customer verification and ownership-scoped account, line, and bill queries."""

    def __init__(
        self,
        customer_repo: CustomerRepository,
        line_repo: LineRepository,
        bill_repo: BillRepository,
        workflow_repo: WorkflowRepository,
        plan_repo: PlanRepository | None = None,
    ) -> None:
        self.customer_repo = customer_repo
        self.line_repo = line_repo
        self.bill_repo = bill_repo
        self.workflow_repo = workflow_repo
        self.plan_repo = plan_repo or PlanRepository(customer_repo.db)

    def list_plans(self) -> tuple[bool, dict[str, Any], str | None, str | None]:
        """Return all available telecom plans from the seeded catalog."""
        plans = self.plan_repo.list_all()
        return True, {"plans": [p.model_dump() for p in plans]}, None, None

    def lookup_customer(
        self,
        *,
        customer_id: str | None = None,
        phone_number: str | None = None,
        full_name: str | None = None,
        date_of_birth: str | None = None,
    ) -> tuple[bool, dict[str, Any], str | None, str | None]:
        """Verify lookup parameters and return customer profile if found.

        Returns (ok, data, error_code, policy_message).
        """
        decision = PolicyGuard.check_lookup_verification(
            customer_id=customer_id,
            phone_number=phone_number,
            full_name=full_name,
            date_of_birth=date_of_birth,
        )
        if not decision.allowed:
            return False, {}, decision.error_code, decision.message

        customer: CustomerRecord | None = None
        attempted_by = "verification details"
        if customer_id and customer_id.strip():
            attempted_by = f"customer_id='{customer_id.strip()}'"
            customer = self.customer_repo.get_by_id(customer_id)
        elif phone_number and phone_number.strip():
            attempted_by = f"phone_number='{phone_number.strip()}'"
            customer = self.customer_repo.get_by_phone(phone_number)
        elif full_name and date_of_birth:
            attempted_by = f"full_name='{full_name.strip()}' and date_of_birth='{date_of_birth.strip()}'"
            customer = self.customer_repo.get_by_name_and_dob(full_name, date_of_birth)

        if customer is None:
            return (
                False,
                {},
                "NOT_FOUND",
                (
                    f"No matching customer account was found for {attempted_by}. "
                    "Verify the identifier and ensure you used the right parameter "
                    "(customer_id, phone_number, or full_name + date_of_birth)."
                ),
            )

        active_workflows = self.workflow_repo.list_active_for_customer(customer.customer_id)
        return (
            True,
            {
                "customer": _serialize_customer(customer),
                "active_workflows": [wf.model_dump() for wf in active_workflows],
            },
            None,
            None,
        )

    def get_account_summary(self, customer_id: str) -> tuple[bool, dict[str, Any], str | None, str | None]:
        customer = self.customer_repo.get_by_id(customer_id)
        if customer is None:
            return False, {}, "NOT_FOUND", f"Customer {customer_id} not found."

        lines = self.line_repo.list_by_customer(customer_id)
        bills = self.bill_repo.list_by_customer(customer_id)
        active_workflows = self.workflow_repo.list_active_for_customer(customer_id)

        return (
            True,
            {
                "customer": _serialize_customer(customer),
                "line_count": len(lines),
                "lines": [_serialize_line(line) for line in lines],
                "bills": [
                    {
                        "bill_id": b.bill_id,
                        "period_start": b.period_start,
                        "period_end": b.period_end,
                        "due_date": b.due_date,
                        "total_due": b.total_due,
                        "status": b.status,
                    }
                    for b in bills
                ],
                "active_workflows": [wf.model_dump() for wf in active_workflows],
            },
            None,
            None,
        )

    def get_line_details(
        self,
        customer_id: str,
        *,
        line_id: str | None = None,
        phone_number: str | None = None,
    ) -> tuple[bool, dict[str, Any], str | None, str | None]:
        if line_id:
            line = self.line_repo.get_by_id(line_id)
            if line is None:
                return False, {}, "NOT_FOUND", f"Line {line_id} was not found."
            if line.customer_id != customer_id:
                return (
                    False,
                    {},
                    "POLICY_VIOLATION",
                    "You are not authorized to view a line belonging to another customer.",
                )
            return True, {"lines": [_serialize_line(line)]}, None, None

        lines = self.line_repo.list_by_customer(customer_id)
        if phone_number:
            target = _normalize_phone(phone_number)
            matched = [
                line
                for line in lines
                if _normalize_phone(line.phone_number) == target
            ]
            if not matched:
                return (
                    False,
                    {},
                    "NOT_FOUND",
                    f"No line matching phone number {phone_number} belongs to this customer.",
                )
            return True, {"lines": [_serialize_line(line) for line in matched]}, None, None

        return True, {"lines": [_serialize_line(line) for line in lines]}, None, None

    def get_customer_bills(
        self,
        customer_id: str,
        *,
        bill_id: str | None = None,
    ) -> tuple[bool, dict[str, Any], str | None, str | None]:
        if bill_id:
            bill = self.bill_repo.get_by_id(bill_id)
            if bill is None:
                return False, {}, "NOT_FOUND", f"Bill {bill_id} was not found."
            if bill.customer_id != customer_id:
                return (
                    False,
                    {},
                    "POLICY_VIOLATION",
                    "You are not authorized to view a bill belonging to another customer.",
                )
            return True, {"bills": [bill.model_dump()]}, None, None

        bills = self.bill_repo.list_by_customer(customer_id)
        return True, {"bills": [b.model_dump() for b in bills]}, None, None
