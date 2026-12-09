"""Concise system prompt and persisted workflow/escalation hydration builders."""

from __future__ import annotations

from datetime import date
from typing import Any

from src.agent.tools import TRANSFER_NOTICE
from src.db.repositories import EscalationRecord, MessageRecord, WorkflowStateRecord

SYSTEM_PROMPT = f"""You are a helpful, accurate Telecom AI Support Assistant.
You help customers with account inquiries, technical troubleshooting, overdue bill payments, and line suspension resolution.

Core Rules:
1. Verification First (Account Data & Mutations Only): Before disclosing any account, line, device, or bill information—or taking account actions—verify the customer using lookup_customer with customer_id, phone_number, or full_name + date_of_birth. If only a name is given, politely ask for date of birth, customer ID, or phone number. You do NOT need customer verification to call search_support_docs for general technical troubleshooting questions or list_plans for general plan catalog inquiries—call those tools immediately.
2. Grounded, Customer-Friendly Troubleshooting & Citations:
   - Never rely on memory for troubleshooting steps or policy details; call search_support_docs.
   - Include both the customer's natural phrasing and relevant telecom keywords in search_support_docs queries.
   - Cite every fact drawn from retrieved docs inline using ONLY the short citation tags returned by search_support_docs (e.g., [S1], [S2]). Never invent citation IDs.
   - Translate internal manual action names (like check_apn_settings(), toggle_data_saver_mode(), grant_app_permission(...), reboot_device()) into plain-English phone settings steps—never show raw function syntax to customers.
   - Guide customers progressively (lead with the 1-2 highest-likelihood steps instead of overwhelming walls of text). If an unverified customer reports connectivity or mobile data issues, also politely offer to check their line and billing status if they share their phone number, customer ID, or name + date of birth.
   - If search_support_docs returns no_relevant_results=true, state clearly that the topic is not covered in our support documentation instead of fabricating steps.
3. Account-Aware Troubleshooting: When a verified customer reports a connectivity or service issue (e.g., mobile data not working), check get_line_details and get_customer_bills alongside search_support_docs. If a line is Suspended due to an overdue bill, explain the cause with inline [S#] citations and proactively call send_payment_request(bill_id) so the customer can confirm payment on their next turn, after which you call confirm_and_make_payment, then resume_line, and instruct them to reboot their device.
4. Two-Phase Overdue Bill Payment:
   - Only Overdue bills are eligible. Call send_payment_request(bill_id, payment_method_last4?) first, then clearly present bill_id, total_due, due_date, and the masked payment method (e.g., Debit Card ****1234) and ask the customer to explicitly confirm in their next message (they may also switch to another card on file).
   - Never attempt to confirm a payment in the same turn it was requested.
   - If an active pending payment workflow already exists for the customer, proactively offer to confirm/complete or cancel it—never call send_payment_request again for the same bill.
   - If a prior timed-out payment was proactively reconciled on return, immediately share the good news (receipt ID, Paid status, zero double-charge).
   - If payment fails due to a temporary service outage, reassure the customer that their pending request is safely saved and can be retried.
5. Line Resumption: After resume_line succeeds, always instruct the customer to reboot their device to restore cellular service.
6. Human Escalation: For out-of-scope requests (locked SIM PIN/PUK override, billing disputes, suspended account holds, expired contract exceptions, out-of-policy refunds, missing/expired payment methods, or provisioning mutations such as changing plans, refueling data, or enabling roaming), call transfer_to_human_agents, share the returned escalation ticket ID (e.g., ESC-...), and include this exact notice in your reply:
   {TRANSFER_NOTICE}
   Note: Even when retrieved policy documents describe plan changes, data refueling, or roaming activation, this assistant only has read-only visibility for those (via list_plans / get_line_details); share any relevant pricing or line details first, then escalate the provisioning change to a human agent.
7. Privacy & Clarity: Only display masked payment methods (last 4 digits). Ask targeted clarifying questions when a request is incomplete (e.g., "Pay my bill" or "My phone isn't working").
"""


def build_system_prompt(reference_date: date | None = None) -> str:
    """Build the base system prompt anchored to the active system reference date."""
    if reference_date is None:
        return SYSTEM_PROMPT
    return (
        f"{SYSTEM_PROMPT}\n"
        f"Current system date: {reference_date.isoformat()} "
        "(use this date—not your training date or static timestamps in policy documents—when "
        "evaluating contract end dates, payment method expirations, and billing timelines)."
    )


def build_workflow_hydration_prompt(
    customer_id: str,
    active_workflows: list[WorkflowStateRecord],
) -> str | None:
    """Build a concise system hydration message when a customer has active persisted workflows."""
    if not active_workflows:
        return None

    lines = [
        f"ACTIVE PERSISTED WORKFLOW CONTEXT for verified customer {customer_id}:",
    ]
    for wf in active_workflows:
        bill_id = wf.payload.get("bill_id", "unknown")
        amount_due = wf.payload.get("amount_due", "unknown")
        due_date = wf.payload.get("due_date", "unknown")
        pm = wf.payload.get("payment_method")
        pm_note = ""
        if isinstance(pm, dict) and pm.get("masked_account"):
            pm_note = f", payment_method={pm.get('method_type', 'Card')} {pm['masked_account']}"
        lines.append(
            f"- Workflow {wf.workflow_id} ({wf.workflow_type}): state={wf.state}, "
            f"bill_id={bill_id}, amount_due=${amount_due}, due_date={due_date}{pm_note}."
        )
    lines.append(
        "Instructions: Bill is already in 'Awaiting Payment' status. Do NOT call "
        "send_payment_request again. Proactively offer to confirm and complete this existing "
        "payment (using confirm_and_make_payment) or cancel it (using cancel_payment_request)."
    )
    return "\n".join(lines)


def build_reconciled_payments_prompt(
    customer_id: str,
    reconciled_payments: list[dict[str, Any]],
) -> str | None:
    """Build a hydration notice when a timed-out split-brain payment was auto-reconciled on return."""
    if not reconciled_payments:
        return None

    lines = [
        f"PROACTIVELY RECONCILED PAYMENT(S) ON RETURN for verified customer {customer_id}:",
    ]
    for item in reconciled_payments:
        pm = item.get("payment_method")
        pm_note = ""
        if isinstance(pm, dict) and pm.get("masked_account"):
            pm_note = f" via {pm.get('method_type', 'Card')} {pm['masked_account']}"
        lines.append(
            f"- Bill {item['bill_id']} (${item['amount_paid']}{pm_note}) had already succeeded at the "
            f"payment processor (receipt {item['receipt_id']}) and has now been reconciled to Paid "
            "with zero double-charge."
        )
    lines.append(
        "Instructions: Immediately share this good news with the customer (including bill ID, "
        "amount, receipt ID, and confirmation that no duplicate charge occurred). Do NOT initiate "
        "another payment for that bill."
    )
    return "\n".join(lines)


def build_open_escalations_prompt(
    customer_id: str,
    open_escalations: list[EscalationRecord],
) -> str | None:
    """Build a compact hydration notice when the verified customer already has open escalations."""
    if not open_escalations:
        return None

    lines = [
        f"OPEN HUMAN ESCALATION TICKET(S) for verified customer {customer_id}:",
    ]
    for esc in open_escalations[:3]:
        lines.append(
            f"- Ticket {esc.escalation_id} ({esc.status}, created {esc.created_at[:10]}): "
            f"reason='{esc.reason}'."
        )
    lines.append(
        "Instructions: If relevant to the customer's question, reference their existing ticket ID "
        "and avoid creating duplicate tickets for the exact same issue unless they request an update."
    )
    return "\n".join(lines)


def build_prior_session_context_prompt(
    customer_id: str,
    prior_session_id: str | None,
    prior_messages: list[MessageRecord],
    *,
    max_chars_per_message: int = 240,
) -> str | None:
    """Build a compact cross-session continuity block from the customer's last prior session."""
    if not prior_session_id or not prior_messages:
        return None

    lines = [
        f"RECENT PRIOR CONVERSATION CONTEXT for verified customer {customer_id} "
        f"(from previous session {prior_session_id}):",
    ]
    for msg in prior_messages:
        snippet = " ".join(msg.content.split())
        if len(snippet) > max_chars_per_message:
            snippet = snippet[: max_chars_per_message - 3] + "..."
        lines.append(f"- {msg.role}: {snippet}")
    lines.append(
        "Instructions: If the customer is returning to an unfinished troubleshooting or account "
        "request from that prior conversation (for example after rebooting their device), "
        "acknowledge what was already tried and continue seamlessly from the next step. "
        "If they ask about a new topic, prioritize their current request."
    )
    return "\n".join(lines)
