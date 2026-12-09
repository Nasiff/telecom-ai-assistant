"""OpenAI-compatible Chat Completions client and deterministic ScriptedLLMClient."""

from __future__ import annotations

import json
import random
import re
import time
from typing import Any, Callable, Protocol

import openai
from pydantic import BaseModel, Field


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ToolCall(BaseModel):
    id: str
    name: str
    arguments_raw: str


class LLMResponse(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage | None = None


class LLMClient(Protocol):
    """Protocol implemented by both live OpenAI-compatible and scripted offline clients."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.0,
    ) -> LLMResponse: ...


_TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504, 520, 522, 524}


class _EmptyCompletionError(RuntimeError):
    """Raised when an OpenAI-compatible gateway returns an empty choices payload."""


class OpenAICompatibleLLMClient:
    """Official openai SDK client targeting standard /v1/chat/completions with bounded retries."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.5,
    ) -> None:
        self.model = model
        self.max_retries = max(0, max_retries)
        self.retry_base_delay_seconds = max(0.0, retry_base_delay_seconds)
        self._client = openai.OpenAI(
            api_key=api_key or "local",
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,  # Explicit bounded retry loop below
        )

    def _is_retryable(self, exc: Exception) -> bool:
        if isinstance(
            exc,
            (
                openai.APIConnectionError,
                openai.APITimeoutError,
                openai.RateLimitError,
                _EmptyCompletionError,
                json.JSONDecodeError,
            ),
        ):
            return True
        if isinstance(exc, openai.APIStatusError):
            return exc.status_code in _TRANSIENT_STATUS_CODES
        return False

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.0,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                choices = getattr(resp, "choices", None)
                if not choices or getattr(choices[0], "message", None) is None:
                    raise _EmptyCompletionError("Upstream LLM returned an empty choices payload.")
                choice = choices[0].message

                parsed_calls: list[ToolCall] = []
                for tc in choice.tool_calls or []:
                    parsed_calls.append(
                        ToolCall(
                            id=tc.id,
                            name=tc.function.name,
                            arguments_raw=tc.function.arguments or "{}",
                        )
                    )

                usage: TokenUsage | None = None
                if resp.usage is not None:
                    usage = TokenUsage(
                        prompt_tokens=int(getattr(resp.usage, "prompt_tokens", 0) or 0),
                        completion_tokens=int(getattr(resp.usage, "completion_tokens", 0) or 0),
                        total_tokens=int(getattr(resp.usage, "total_tokens", 0) or 0),
                    )

                return LLMResponse(
                    content=choice.content,
                    tool_calls=parsed_calls,
                    usage=usage,
                )
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries and self._is_retryable(exc):
                    delay = self.retry_base_delay_seconds * (2**attempt)
                    jitter = random.uniform(0.0, delay * 0.25)
                    time.sleep(delay + jitter)
                    continue
                raise

        assert last_exc is not None
        raise last_exc


ScriptStep = LLMResponse | Callable[[list[dict[str, Any]], list[dict[str, Any]]], LLMResponse]


class ScriptedLLMClient:
    """Deterministic offline LLM client for tests and zero-key mock mode."""

    def __init__(self, steps: list[ScriptStep] | None = None) -> None:
        self._steps: list[ScriptStep] = list(steps) if steps else []
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls.append({"messages": list(messages), "tools": tools, "temperature": temperature})
        if self._steps:
            step = self._steps.pop(0)
            if callable(step):
                return step(messages, tools)
            return step
        return self._fallback_mock_response(messages)

    @staticmethod
    def _fallback_mock_response(messages: list[dict[str, Any]]) -> LLMResponse:
        """Interactive offline fallback so LLM_MODE=mock supports all 3 journeys cleanly in CLI/API."""
        last_msg = messages[-1]

        # Track whether customer is verified and whether an active pending bill exists in context
        verified_customer_id: str | None = None
        pending_bill_id: str | None = None

        sys_content = str(messages[0].get("content", "")) if messages else ""
        hyd_cid = re.search(r"verified customer (C\d{4})", sys_content)
        if hyd_cid:
            verified_customer_id = hyd_cid.group(1)
        hyd_bill = re.search(r"bill_id=(B\d{4})", sys_content)
        if hyd_bill:
            pending_bill_id = hyd_bill.group(1)

        latest_user_text = ""
        for msg in messages:
            role = msg.get("role")
            if role == "user" and not str(msg.get("content", "")).startswith("[SYSTEM "):
                latest_user_text = str(msg.get("content", ""))
            elif role == "tool":
                try:
                    t_payload = json.loads(str(msg.get("content", "{}")))
                except json.JSONDecodeError:
                    continue
                if t_payload.get("ok"):
                    t_data = t_payload.get("data", {})
                    if "customer" in t_data and isinstance(t_data["customer"], dict):
                        verified_customer_id = t_data["customer"].get("customer_id", verified_customer_id)
                    if t_data.get("workflow_state") in ("AWAITING_CONFIRMATION", "FAILED_RETRYABLE") and t_data.get("bill_id"):
                        pending_bill_id = str(t_data["bill_id"])
                    elif t_data.get("workflow_state") in ("COMPLETED", "CANCELLED"):
                        pending_bill_id = None

        if last_msg.get("role") == "tool":
            tool_name = str(last_msg.get("name", ""))
            payload = json.loads(str(last_msg.get("content", "{}")))
            if payload.get("ok") is False and payload.get("policy_message"):
                return LLMResponse(content=str(payload["policy_message"]))
            data = payload.get("data", {})

            if tool_name == "lookup_customer":
                cust = data.get("customer", {})
                active_wfs = data.get("active_workflows", [])
                lower_u = latest_user_text.lower()
                bill_match = re.search(r"\b(B\d{4})\b", latest_user_text, re.IGNORECASE)
                if bill_match and any(w in lower_u for w in ("pay", "overdue", "bill")) and not active_wfs:
                    return LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="call_mock_pay_req",
                                name="send_payment_request",
                                arguments_raw=json.dumps({"bill_id": bill_match.group(1).upper()}),
                            )
                        ]
                    )
                if any(w in lower_u for w in ("account", "plan", "line", "bill", "usage", "summary", "pay")):
                    if not active_wfs:
                        return LLMResponse(
                            tool_calls=[
                                ToolCall(
                                    id="call_mock_summary",
                                    name="get_account_summary",
                                    arguments_raw="{}",
                                )
                            ]
                        )
                greeting = f"Verified {cust.get('full_name')} ({cust.get('customer_id')}) — Account status: {cust.get('account_status')}."
                if active_wfs:
                    wf = active_wfs[0]
                    wf_payload = wf.get("payload", {})
                    greeting += (
                        f" You have an active pending payment request ({wf.get('state')}) for bill "
                        f"{wf_payload.get('bill_id')} (${wf_payload.get('amount_due')}, due {wf_payload.get('due_date')}). "
                        "Would you like to confirm and complete it or cancel it?"
                    )
                return LLMResponse(content=greeting)

            if tool_name == "list_plans":
                plans = data.get("plans", [])
                lines_txt = [
                    f"- {p['name']} ({p['plan_id']}): ${p['price_per_month']:.2f}/mo, "
                    f"{p['data_limit_gb']} GB data, ${p['data_refueling_price_per_gb']:.2f}/GB refueling"
                    for p in plans
                ]
                return LLMResponse(content="Available Telecom Plans:\n" + "\n".join(lines_txt))

            if tool_name == "get_account_summary":
                cust = data.get("customer", {})
                lines = data.get("lines", [])
                bills = data.get("bills", [])
                pms = ", ".join(
                    f"{pm['method_type']} {pm['masked_account']}" for pm in cust.get("payment_methods", [])
                ) or "None"
                line_bits = ", ".join(
                    f"{ln['line_id']} ({ln['status']}, {ln['data_used_gb']}/{ln['effective_data_limit_gb']} GB)"
                    for ln in lines
                ) or "None"
                bill_bits = ", ".join(
                    f"{b['bill_id']} (${b['total_due']:.2f}, {b['status']}, due {b['due_date']})"
                    for b in bills
                ) or "None"
                return LLMResponse(
                    content=(
                        f"Account Summary for {cust.get('full_name')} ({cust.get('customer_id')}):\n"
                        f"- Status: {cust.get('account_status')}\n"
                        f"- Payment Methods: {pms}\n"
                        f"- Lines ({len(lines)}): {line_bits}\n"
                        f"- Bills: {bill_bits}"
                    )
                )

            if tool_name == "send_payment_request":
                return LLMResponse(
                    content=(
                        f"I've initiated a payment request for bill {data.get('bill_id')} "
                        f"(${float(data.get('total_due', 0)):.2f}, due {data.get('due_date')}). "
                        "Please reply 'confirm' in your next message to complete payment, or 'cancel' to cancel."
                    )
                )

            if tool_name == "confirm_and_make_payment":
                return LLMResponse(
                    content=(
                        f"Payment of ${float(data.get('amount_paid', 0)):.2f} for bill {data.get('bill_id')} "
                        f"succeeded (receipt {data.get('receipt_id')}) and has been verified as Paid."
                    )
                )

            if tool_name == "cancel_payment_request":
                return LLMResponse(
                    content=(
                        f"Cancelled the pending payment request for bill {data.get('bill_id')}. "
                        f"Bill status is back to {data.get('bill_status')}."
                    )
                )

            if tool_name == "resume_line":
                return LLMResponse(
                    content=(
                        f"Line {data.get('line_id')} is now {data.get('status')}. "
                        "Please reboot your device now to restore cellular service."
                    )
                )

            if "chunks" in data:
                chunks = data["chunks"]
                if not chunks:
                    return LLMResponse(
                        content="I could not find coverage for that topic in our support documentation."
                    )
                first = chunks[0]
                snippet = first["content"].replace("\n", " ").strip()[:280]
                return LLMResponse(
                    content=f"Based on our support guide ({first['section_title']}): {snippet} [{first['citation_id']}]."
                )

            if "transfer_notice" in data:
                return LLMResponse(content=str(data["transfer_notice"]))

            return LLMResponse(content=f"Account update: {json.dumps(data)}")

        user_text = str(last_msg.get("content", ""))
        lower_text = user_text.lower()

        # Verification triggers (customer ID, phone number, or DOB)
        cid_match = re.search(r"\b(C\d{4})\b", user_text, re.IGNORECASE)
        phone_match = re.search(r"\b(\d{3}-\d{3}-\d{4})\b", user_text)
        if cid_match and verified_customer_id != cid_match.group(1).upper():
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_mock_lookup",
                        name="lookup_customer",
                        arguments_raw=json.dumps({"customer_id": cid_match.group(1).upper()}),
                    )
                ]
            )
        if phone_match and verified_customer_id is None:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_mock_lookup_phone",
                        name="lookup_customer",
                        arguments_raw=json.dumps({"phone_number": phone_match.group(1)}),
                    )
                ]
            )

        # Public plan catalog query
        if any(phrase in lower_text for phrase in ("what plans", "available plans", "list plans", "plan options")):
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_mock_plans",
                        name="list_plans",
                        arguments_raw="{}",
                    )
                ]
            )

        # Pending payment confirmation or cancellation
        bill_match = re.search(r"\b(B\d{4})\b", user_text, re.IGNORECASE)
        target_bill = bill_match.group(1).upper() if bill_match else pending_bill_id

        if pending_bill_id and any(w in lower_text for w in ("cancel", "nevermind", "abort")):
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_mock_cancel",
                        name="cancel_payment_request",
                        arguments_raw=json.dumps({"bill_id": pending_bill_id}),
                    )
                ]
            )
        if pending_bill_id and any(w in lower_text for w in ("confirm", "yes", "go ahead", "retry", "complete")):
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_mock_confirm",
                        name="confirm_and_make_payment",
                        arguments_raw=json.dumps({"bill_id": pending_bill_id}),
                    )
                ]
            )

        # Payment initiation
        if any(w in lower_text for w in ("pay", "overdue")):
            if verified_customer_id is None:
                return LLMResponse(
                    content=(
                        "I'd be happy to help with your bill payment. First, please verify your account "
                        "with your customer ID (e.g., C1002), phone number, or full name and date of birth."
                    )
                )
            if target_bill:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="call_mock_send_pay",
                            name="send_payment_request",
                            arguments_raw=json.dumps({"bill_id": target_bill}),
                        )
                    ]
                )
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_mock_bills",
                        name="get_customer_bills",
                        arguments_raw="{}",
                    )
                ]
            )

        # Line resumption
        line_match = re.search(r"\b(L\d{4})\b", user_text, re.IGNORECASE)
        if "resume" in lower_text and line_match:
            if verified_customer_id is None:
                return LLMResponse(
                    content="Please verify your account first (customer ID, phone number, or full name + DOB)."
                )
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_mock_resume",
                        name="resume_line",
                        arguments_raw=json.dumps({"line_id": line_match.group(1).upper()}),
                    )
                ]
            )

        # Account / billing / line inquiry
        if any(w in lower_text for w in ("account", "my bill", "my plan", "my line", "usage", "summary")):
            if verified_customer_id is None:
                return LLMResponse(
                    content=(
                        "To check your account details, please verify your identity with your "
                        "customer ID, phone number, or full name and date of birth."
                    )
                )
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_mock_summary",
                        name="get_account_summary",
                        arguments_raw="{}",
                    )
                ]
            )

        # Default: search technical support manual & policy docs
        return LLMResponse(
            tool_calls=[
                ToolCall(
                    id="call_mock_search",
                    name="search_support_docs",
                    arguments_raw=json.dumps({"query": user_text, "top_k": 4}),
                )
            ]
        )
