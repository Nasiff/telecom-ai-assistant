"""Typed tool contracts, server-injected ToolContext, and portable function-calling schemas."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from src.db.repositories import EscalationRepository
from src.retrieval.grounding import TurnCitationRegistry
from src.retrieval.index import BM25Retriever
from src.services.account_service import AccountService
from src.services.billing_service import BillingService

TRANSFER_NOTICE = "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON."


class ToolResult(BaseModel):
    """Standardized tool response envelope returned to the orchestrator and LLM."""

    ok: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    policy_message: str | None = None


@dataclass
class ToolContext:
    """Server-side execution context injected by the orchestrator (never trusted from LLM args)."""

    session_id: str
    turn_id: str
    trace_id: str
    customer_id: str | None = None
    citation_registry: TurnCitationRegistry = field(default_factory=TurnCitationRegistry)


def _clean_optional_str(value: Any) -> str | None:
    """Normalize empty or placeholder string tool arguments (e.g. '', 'null', 'none') to None."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"null", "none", "n/a"}:
        return None
    return text


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return portable OpenAI-compatible Chat Completions function-calling tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": "lookup_customer",
                "description": (
                    "Verify and bind a customer to the active session using customer_id, "
                    "phone_number, or full_name together with date_of_birth (YYYY-MM-DD). "
                    "Pass an empty string \"\" for any unused parameter. "
                    "Name-only lookups without DOB are rejected by policy."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_id": {
                            "type": "string",
                            "description": "Customer ID (e.g. C1002), or empty string if not provided",
                        },
                        "phone_number": {
                            "type": "string",
                            "description": "Customer or line telephone number (e.g. 555-123-1002), or empty string if not provided",
                        },
                        "full_name": {
                            "type": "string",
                            "description": "Customer full name, or empty string if not provided",
                        },
                        "date_of_birth": {
                            "type": "string",
                            "description": "Customer date of birth in YYYY-MM-DD format (required with full_name), or empty string if not provided",
                        },
                    },
                    "required": ["customer_id", "phone_number", "full_name", "date_of_birth"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_plans",
                "description": (
                    "List all available telecom service plans with monthly prices, data limits (GB), "
                    "and data refueling prices per GB. Does not require customer verification."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_account_summary",
                "description": (
                    "Get the verified customer's account overview including masked payment methods, "
                    "all lines with plan/data usage, bills, and any active pending payment workflows."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_line_details",
                "description": (
                    "Get detailed line status, plan allowance, data usage + refueled GB, roaming status, "
                    "contract end date, suspension info, and device details for the verified customer."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "line_id": {"type": "string", "description": "Optional line ID, e.g. L1004"},
                        "phone_number": {"type": "string", "description": "Optional line phone number"},
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_customer_bills",
                "description": (
                    "Get billing statements and itemized line items for the verified customer."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "bill_id": {"type": "string", "description": "Optional bill ID, e.g. B1005"},
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_support_docs",
                "description": (
                    "Search the technical support manual and telecom policy documents. "
                    "Always include BOTH the customer's raw symptom phrasing AND relevant telecom "
                    "synonyms/keywords (for example: 'photos won't text' -> 'photos won't text MMS APN "
                    "MMSC mobile data'; 'internet dead with bars' -> 'internet dead with bars mobile data "
                    "Data Saver VPN roaming network mode suspended'). Returns [S1], [S2], ... chunks "
                    "that MUST be cited inline using those exact [S#] IDs."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query with raw phrasing and telecom keywords"},
                        "top_k": {"type": "integer", "description": "Number of chunks to return (default 4)"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "send_payment_request",
                "description": (
                    "Phase 1 of overdue bill payment. Validates that the bill belongs to the verified "
                    "customer, has status Overdue, and has a valid unexpired payment method on file; "
                    "locks the bill to Awaiting Payment and creates a persisted payment workflow. "
                    "After calling this, present bill_id, total_due, due_date, and the masked payment "
                    "method, and wait for customer confirmation in the next turn."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "bill_id": {"type": "string", "description": "Overdue bill ID, e.g. B1005"},
                        "payment_method_last4": {
                            "type": "string",
                            "description": "Optional last 4 digits of the payment method on file to use (defaults to first valid method)",
                        },
                    },
                    "required": ["bill_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "confirm_and_make_payment",
                "description": (
                    "Phase 2 of overdue bill payment. Call ONLY in a subsequent turn after the customer "
                    "explicitly confirms the pending payment request (or asks to retry a failed payment). "
                    "Charges the payment gateway idempotently, updates the bill to Paid, and verifies payment."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "bill_id": {"type": "string", "description": "Pending bill ID, e.g. B1005"},
                        "payment_method_last4": {
                            "type": "string",
                            "description": "Optional last 4 digits if the customer specifies a different card on file at confirmation",
                        },
                    },
                    "required": ["bill_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "cancel_payment_request",
                "description": (
                    "Cancel the verified customer's active pending payment request and revert the bill to Overdue."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "bill_id": {"type": "string", "description": "Pending bill ID to cancel"},
                    },
                    "required": ["bill_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "resume_line",
                "description": (
                    "Resume a suspended line for the verified customer after all overdue bills are paid "
                    "and provided the line's contract end date has not passed. When resumed, instruct the "
                    "customer to reboot their device."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "line_id": {"type": "string", "description": "Suspended line ID, e.g. L1003"},
                    },
                    "required": ["line_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "transfer_to_human_agents",
                "description": (
                    "Transfer the customer to a human agent when the request is outside supported actions "
                    "(e.g., locked SIM PIN/PUK override, billing dispute, expired contract exception, "
                    "or out-of-policy refund)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reason": {"type": "string", "description": "Reason for escalation"},
                        "summary_context": {
                            "type": "string",
                            "description": "Concise summary of verified customer context and steps tried",
                        },
                    },
                    "required": ["reason", "summary_context"],
                },
            },
        },
    ]


class ToolRegistry:
    """Executes typed LLM tool calls using server-injected ToolContext."""

    def __init__(
        self,
        *,
        account_service: AccountService,
        billing_service: BillingService,
        retriever: BM25Retriever,
        escalation_repo: EscalationRepository | None = None,
    ) -> None:
        self.account_service = account_service
        self.billing_service = billing_service
        self.retriever = retriever
        self.escalation_repo = escalation_repo or EscalationRepository(billing_service.db)

    def execute(self, name: str, arguments_raw: str, ctx: ToolContext) -> ToolResult:
        try:
            args = json.loads(arguments_raw) if arguments_raw.strip() else {}
            if not isinstance(args, dict):
                return ToolResult(
                    ok=False,
                    error_code="INVALID_ARGUMENTS",
                    policy_message="Tool arguments must be a JSON object.",
                )
        except json.JSONDecodeError as exc:
            return ToolResult(
                ok=False,
                error_code="INVALID_ARGUMENTS",
                policy_message=f"Malformed JSON in tool arguments: {exc.msg}. Please retry with valid JSON.",
            )

        if name == "lookup_customer":
            ok, data, err, msg = self.account_service.lookup_customer(
                customer_id=_clean_optional_str(args.get("customer_id")),
                phone_number=_clean_optional_str(args.get("phone_number")),
                full_name=_clean_optional_str(args.get("full_name")),
                date_of_birth=_clean_optional_str(args.get("date_of_birth")),
            )
            if ok:
                resolved_cid = data["customer"]["customer_id"]
                # Prevent cross-customer context mixing by locking a session to one customer
                if ctx.customer_id is not None and ctx.customer_id != resolved_cid:
                    return ToolResult(
                        ok=False,
                        error_code="POLICY_VIOLATION",
                        policy_message=(
                            f"This session is already verified for customer {ctx.customer_id}. "
                            "For privacy and security, please start a new session to access a "
                            "different customer account."
                        ),
                    )
                ctx.customer_id = resolved_cid
            return ToolResult(ok=ok, data=data, error_code=err, policy_message=msg)

        if name == "list_plans":
            ok, data, err, msg = self.account_service.list_plans()
            return ToolResult(ok=ok, data=data, error_code=err, policy_message=msg)

        if name == "search_support_docs":
            query = str(args.get("query", "")).strip()
            if not query:
                return ToolResult(
                    ok=False,
                    error_code="INVALID_ARGUMENTS",
                    policy_message="search_support_docs requires a non-empty query string.",
                )
            raw_top_k = args.get("top_k", 4)
            top_k = int(raw_top_k) if isinstance(raw_top_k, int) and raw_top_k > 0 else 4
            hits = self.retriever.search(query, top_k=min(top_k, 8))
            labeled = ctx.citation_registry.register_results(hits)
            return ToolResult(
                ok=True,
                data={
                    "query": query,
                    "chunk_count": len(labeled),
                    "no_relevant_results": len(labeled) == 0,
                    "chunks": labeled,
                },
            )

        if name == "transfer_to_human_agents":
            reason = str(args.get("reason", "")).strip() or "Customer request requires human agent."
            summary = str(args.get("summary_context", "")).strip() or reason
            snapshot: dict[str, Any] = {}
            if ctx.customer_id:
                ok_acc, acc_data, _, _ = self.account_service.get_account_summary(ctx.customer_id)
                if ok_acc:
                    snapshot = {
                        "customer_id": ctx.customer_id,
                        "account_status": acc_data.get("customer", {}).get("account_status"),
                        "line_statuses": [
                            {"line_id": l["line_id"], "status": l["status"]}
                            for l in acc_data.get("lines", [])
                        ],
                        "bills": [
                            {
                                "bill_id": b["bill_id"],
                                "status": b["status"],
                                "total_due": b["total_due"],
                            }
                            for b in acc_data.get("bills", [])
                        ],
                        "active_workflows": [
                            {
                                "workflow_id": wf["workflow_id"],
                                "state": wf["state"],
                                "bill_id": wf.get("payload", {}).get("bill_id"),
                            }
                            for wf in acc_data.get("active_workflows", [])
                        ],
                    }
            esc = self.escalation_repo.create(
                session_id=ctx.session_id,
                customer_id=ctx.customer_id,
                reason=reason,
                summary_context=summary,
                account_snapshot=snapshot,
            )
            return ToolResult(
                ok=True,
                data={
                    "transferred": True,
                    "escalation_id": esc.escalation_id,
                    "status": esc.status,
                    "customer_id": ctx.customer_id,
                    "reason": reason,
                    "summary_context": summary,
                    "transfer_notice": TRANSFER_NOTICE,
                },
            )

        # All account-scoped read/write tools require a verified customer_id bound in ToolContext
        if ctx.customer_id is None:
            return ToolResult(
                ok=False,
                error_code="POLICY_VIOLATION",
                policy_message=(
                    "Customer identity has not been verified yet. Call lookup_customer with a "
                    "customer ID, phone number, or full name + date of birth before accessing "
                    "account details or taking account actions."
                ),
            )

        if name == "get_account_summary":
            ok, data, err, msg = self.account_service.get_account_summary(ctx.customer_id)
            return ToolResult(ok=ok, data=data, error_code=err, policy_message=msg)

        if name == "get_line_details":
            ok, data, err, msg = self.account_service.get_line_details(
                ctx.customer_id,
                line_id=args.get("line_id"),
                phone_number=args.get("phone_number"),
            )
            return ToolResult(ok=ok, data=data, error_code=err, policy_message=msg)

        if name == "get_customer_bills":
            ok, data, err, msg = self.account_service.get_customer_bills(
                ctx.customer_id,
                bill_id=args.get("bill_id"),
            )
            return ToolResult(ok=ok, data=data, error_code=err, policy_message=msg)

        if name == "send_payment_request":
            bill_id = str(args.get("bill_id", "")).strip()
            if not bill_id:
                return ToolResult(
                    ok=False,
                    error_code="INVALID_ARGUMENTS",
                    policy_message="send_payment_request requires bill_id.",
                )
            ok, data, err, msg = self.billing_service.send_payment_request(
                customer_id=ctx.customer_id,
                bill_id=bill_id,
                session_id=ctx.session_id,
                turn_id=ctx.turn_id,
                payment_method_last4=args.get("payment_method_last4"),
            )
            return ToolResult(ok=ok, data=data, error_code=err, policy_message=msg)

        if name == "confirm_and_make_payment":
            bill_id = str(args.get("bill_id", "")).strip()
            if not bill_id:
                return ToolResult(
                    ok=False,
                    error_code="INVALID_ARGUMENTS",
                    policy_message="confirm_and_make_payment requires bill_id.",
                )
            ok, data, err, msg = self.billing_service.confirm_and_make_payment(
                customer_id=ctx.customer_id,
                bill_id=bill_id,
                session_id=ctx.session_id,
                turn_id=ctx.turn_id,
                payment_method_last4=args.get("payment_method_last4"),
            )
            return ToolResult(ok=ok, data=data, error_code=err, policy_message=msg)

        if name == "cancel_payment_request":
            bill_id = str(args.get("bill_id", "")).strip()
            if not bill_id:
                return ToolResult(
                    ok=False,
                    error_code="INVALID_ARGUMENTS",
                    policy_message="cancel_payment_request requires bill_id.",
                )
            ok, data, err, msg = self.billing_service.cancel_payment_request(
                customer_id=ctx.customer_id,
                bill_id=bill_id,
            )
            return ToolResult(ok=ok, data=data, error_code=err, policy_message=msg)

        if name == "resume_line":
            line_id = str(args.get("line_id", "")).strip()
            if not line_id:
                return ToolResult(
                    ok=False,
                    error_code="INVALID_ARGUMENTS",
                    policy_message="resume_line requires line_id.",
                )
            ok, data, err, msg = self.billing_service.resume_line(
                customer_id=ctx.customer_id,
                line_id=line_id,
            )
            return ToolResult(ok=ok, data=data, error_code=err, policy_message=msg)

        return ToolResult(
            ok=False,
            error_code="NOT_FOUND",
            policy_message=f"Unknown tool '{name}'.",
        )
