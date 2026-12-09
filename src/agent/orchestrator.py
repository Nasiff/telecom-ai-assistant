"""LangGraph single-agent tool-calling orchestrator with turn locking, grounding, and persistence."""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, Callable, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src.agent.llm import LLMClient, TokenUsage, ToolCall
from src.agent.prompts import (
    build_open_escalations_prompt,
    build_prior_session_context_prompt,
    build_reconciled_payments_prompt,
    build_system_prompt,
    build_workflow_hydration_prompt,
)
from src.agent.tools import TRANSFER_NOTICE, ToolContext, ToolRegistry, get_tool_schemas
from src.db.repositories import EscalationRepository, SessionRepository, WorkflowRepository
from src.observability.logging import get_logger, log_event
from src.retrieval.grounding import CitationReference, validate_and_expand_citations
from src.services.billing_service import BillingService
from src.services.payment_gateway import PaymentGateway

ProgressCallback = Callable[[dict[str, Any]], None]

_TOOL_PROGRESS_LABELS: dict[str, str] = {
    "lookup_customer": "Verifying customer account…",
    "list_plans": "Loading telecom plans…",
    "get_account_summary": "Fetching account overview…",
    "get_line_details": "Checking line & device details…",
    "get_customer_bills": "Reviewing billing statements…",
    "search_support_docs": "Searching support manual & policies…",
    "send_payment_request": "Validating bill & preparing payment request…",
    "confirm_and_make_payment": "Processing payment with external gateway…",
    "cancel_payment_request": "Verifying ledger & cancelling payment request…",
    "resume_line": "Checking policy & reactivating line…",
    "transfer_to_human_agents": "Creating escalation ticket for human agent…",
}

_TOOL_DISPLAY_LABELS: dict[str, str] = {
    "lookup_customer": "Verify customer account",
    "list_plans": "Load telecom plans",
    "get_account_summary": "Fetch account overview",
    "get_line_details": "Check line & device details",
    "get_customer_bills": "Review billing statements",
    "search_support_docs": "Search support manual & policies",
    "send_payment_request": "Prepare payment request",
    "confirm_and_make_payment": "Process payment via gateway",
    "cancel_payment_request": "Cancel payment request",
    "resume_line": "Reactivate suspended line",
    "transfer_to_human_agents": "Escalate to human agent",
}


def _strip_nulls(value: Any) -> Any:
    """Recursively omit None fields from LLM-facing tool JSON to keep token budgets lean."""
    if isinstance(value, dict):
        return {k: _strip_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_strip_nulls(item) for item in value]
    return value


class ToolTraceEntry(BaseModel):
    step: int
    tool_name: str
    tool_label: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    error_code: str | None = None
    latency_ms: float
    result_summary: dict[str, Any] = Field(default_factory=dict)


class TurnResult(BaseModel):
    session_id: str
    turn_id: str
    trace_id: str
    customer_id: str | None = None
    reply: str
    citations: list[CitationReference] = Field(default_factory=list)
    workflow_state: dict[str, Any] | None = None
    tool_trace: list[ToolTraceEntry] = Field(default_factory=list)
    usage: TokenUsage | None = None
    steps_used: int = 0
    grounding_valid: bool = True
    grounding_correction_attempted: bool = False
    degraded: bool = False
    reconciled_payments: list[dict[str, Any]] = Field(default_factory=list)
    escalation_id: str | None = None


class AgentGraphState(TypedDict):
    """Explicit LangGraph state passed across turn-lifecycle nodes."""

    session_id: str
    turn_id: str
    trace_id: str
    user_message: str
    turn_start: float

    messages: list[dict[str, Any]]
    hydrated_customer_id: str | None
    reconciled_payments: list[dict[str, Any]]

    step: int
    pending_tool_calls: list[ToolCall]
    draft_content: str | None

    tool_trace: list[ToolTraceEntry]
    used_doc_retrieval: bool
    transfer_triggered: bool
    escalation_id: str | None
    retry_counts: list[int]
    usage_accum: TokenUsage
    saw_usage: bool

    grounding_correction_attempted: bool
    grounding_valid: bool
    needs_citation_correction: bool
    grounding_invalid_ids: list[str]
    grounding_missing_citations: bool

    degraded: bool
    final_reply: str | None
    final_citations: list[CitationReference]
    result: TurnResult | None


class AgentOrchestrator:
    """LangGraph StateGraph single-agent orchestrator backed by ACID SQLite domain & workflow state."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        session_repo: SessionRepository,
        workflow_repo: WorkflowRepository,
        payment_gateway: PaymentGateway,
        billing_service: BillingService | None = None,
        escalation_repo: EscalationRepository | None = None,
        max_steps: int = 10,
        max_history_messages: int = 20,
        logger: logging.Logger | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.session_repo = session_repo
        self.workflow_repo = workflow_repo
        self.payment_gateway = payment_gateway
        self.billing_service = billing_service or tool_registry.billing_service
        self.escalation_repo = escalation_repo or tool_registry.escalation_repo
        self.max_steps = max(1, max_steps)
        self.max_history_messages = max(2, max_history_messages)
        self.logger = logger or get_logger("telecom_assistant.orchestrator")
        self._tool_schemas = get_tool_schemas()
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        """Assemble and compile the single-agent LangGraph StateGraph."""
        builder = StateGraph(AgentGraphState)

        builder.add_node("hydrate_context", self._node_hydrate_context)
        builder.add_node("call_model", self._node_call_model)
        builder.add_node("execute_tools", self._node_execute_tools)
        builder.add_node("verify_grounding", self._node_verify_grounding)
        builder.add_node("citation_correction", self._node_citation_correction)
        builder.add_node("max_steps_fallback", self._node_max_steps_fallback)
        builder.add_node("finalize_turn", self._node_finalize_turn)

        builder.add_edge(START, "hydrate_context")
        builder.add_edge("hydrate_context", "call_model")

        builder.add_conditional_edges(
            "call_model",
            self._route_after_model,
            {
                "execute_tools": "execute_tools",
                "verify_grounding": "verify_grounding",
                "finalize_turn": "finalize_turn",
            },
        )
        builder.add_conditional_edges(
            "execute_tools",
            self._route_after_tools,
            {
                "call_model": "call_model",
                "max_steps_fallback": "max_steps_fallback",
            },
        )
        builder.add_conditional_edges(
            "verify_grounding",
            self._route_after_grounding,
            {
                "citation_correction": "citation_correction",
                "finalize_turn": "finalize_turn",
            },
        )
        builder.add_edge("citation_correction", "call_model")
        builder.add_edge("max_steps_fallback", "finalize_turn")
        builder.add_edge("finalize_turn", END)

        return builder.compile()

    def get_mermaid_diagram(self) -> str:
        """Return the compiled LangGraph topology as a Mermaid flowchart."""
        return str(self._graph.get_graph().draw_mermaid())

    @staticmethod
    def _get_runtime(config: RunnableConfig) -> tuple[ToolContext, ProgressCallback | None]:
        configurable = config.get("configurable") or {}
        ctx = configurable["ctx"]
        on_event = configurable.get("on_event")
        return ctx, on_event

    @staticmethod
    def _emit(on_event: ProgressCallback | None, event_type: str, **payload: Any) -> None:
        if on_event is not None:
            try:
                on_event({"type": event_type, **payload})
            except Exception:
                pass

    # ------------------------------------------------------------------
    # LangGraph Nodes
    # ------------------------------------------------------------------

    def _node_hydrate_context(
        self, state: AgentGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Persist user message, load bounded history, and hydrate verified customer context into system[0]."""
        ctx, on_event = self._get_runtime(config)
        session_id = state["session_id"]
        turn_id = state["turn_id"]
        trace_id = state["trace_id"]
        user_message = state["user_message"]

        self._emit(on_event, "turn_started", session_id=session_id, turn_id=turn_id, trace_id=trace_id)

        # Load prior persisted messages before appending the new user turn
        history = self.session_repo.list_messages(session_id)
        self.session_repo.add_message(
            session_id=session_id,
            turn_id=turn_id,
            role="user",
            content=user_message,
            trace_id=trace_id,
        )

        base_system_prompt = build_system_prompt(self.billing_service.reference_date)
        messages: list[dict[str, Any]] = [{"role": "system", "content": base_system_prompt}]
        reconciled_payments: list[dict[str, Any]] = []
        hydrated_customer_id: str | None = None

        # Cross-session workflow, reconciliation, escalation & prior-conversation hydration merged into system[0]
        # (ensures compatibility with OpenAI-compatible gateways that disallow mid-thread system roles)
        if ctx.customer_id is not None:
            sys_prompt, newly_reconciled = self._hydrate_customer_context(
                customer_id=ctx.customer_id,
                current_session_id=session_id,
                turn_id=turn_id,
            )
            messages[0]["content"] = sys_prompt
            hydrated_customer_id = ctx.customer_id
            if newly_reconciled:
                reconciled_payments.extend(newly_reconciled)
                self._emit(on_event, "reconciled_on_return", reconciled_payments=newly_reconciled)

        # Reconstruct bounded prior user/assistant conversation turns
        prior_turns = [msg for msg in history if msg.role in ("user", "assistant")]
        for msg in prior_turns[-self.max_history_messages :]:
            messages.append({"role": msg.role, "content": msg.content})

        messages.append({"role": "user", "content": user_message})

        return {
            "messages": messages,
            "hydrated_customer_id": hydrated_customer_id,
            "reconciled_payments": reconciled_payments,
        }

    def _node_call_model(
        self, state: AgentGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Invoke the configured LLMClient, accumulate usage, or degrade gracefully on outage."""
        ctx, on_event = self._get_runtime(config)
        step = state["step"] + 1
        self._emit(on_event, "step_status", step=step, label="Thinking…")

        try:
            response = self.llm_client.complete(state["messages"], self._tool_schemas)
        except Exception as exc:
            log_event(
                self.logger,
                "llm_unavailable",
                level=logging.ERROR,
                trace_id=state["trace_id"],
                session_id=state["session_id"],
                turn_id=state["turn_id"],
                customer_id=ctx.customer_id,
                step=step,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            return {
                "step": step,
                "degraded": True,
                "pending_tool_calls": [],
                "draft_content": None,
                "final_reply": self._build_degraded_reply(state["tool_trace"]),
            }

        usage_accum = state["usage_accum"].model_copy()
        saw_usage = state["saw_usage"]
        if response.usage is not None:
            saw_usage = True
            usage_accum.prompt_tokens += response.usage.prompt_tokens
            usage_accum.completion_tokens += response.usage.completion_tokens
            usage_accum.total_tokens += response.usage.total_tokens

        return {
            "step": step,
            "usage_accum": usage_accum,
            "saw_usage": saw_usage,
            "pending_tool_calls": list(response.tool_calls),
            "draft_content": response.content,
        }

    def _node_execute_tools(
        self, state: AgentGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Execute LLM tool calls with server-injected ToolContext and re-hydrate on first verification."""
        ctx, on_event = self._get_runtime(config)
        session_id = state["session_id"]
        turn_id = state["turn_id"]
        trace_id = state["trace_id"]
        step = state["step"]
        pending_tool_calls = state["pending_tool_calls"]

        messages = list(state["messages"])
        tool_trace = list(state["tool_trace"])
        retry_counts = list(state["retry_counts"])
        reconciled_payments = list(state["reconciled_payments"])
        used_doc_retrieval = state["used_doc_retrieval"]
        transfer_triggered = state["transfer_triggered"]
        escalation_id = state["escalation_id"]
        hydrated_customer_id = state["hydrated_customer_id"]

        assistant_tool_msg: dict[str, Any] = {
            "role": "assistant",
            "content": state["draft_content"],
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments_raw,
                    },
                }
                for tc in pending_tool_calls
            ],
        }
        messages.append(assistant_tool_msg)

        for tc in pending_tool_calls:
            prev_customer_id = ctx.customer_id
            self._emit(
                on_event,
                "tool_started",
                step=step,
                tool_name=tc.name,
                label=_TOOL_PROGRESS_LABELS.get(tc.name, f"Running {tc.name}…"),
            )
            t0 = time.perf_counter()
            tool_result = self.tool_registry.execute(tc.name, tc.arguments_raw, ctx)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if tc.name == "lookup_customer" and tool_result.ok and ctx.customer_id:
                if ctx.customer_id != prev_customer_id:
                    self.session_repo.bind_customer(session_id, ctx.customer_id)

            if tc.name == "search_support_docs" and tool_result.ok:
                if not tool_result.data.get("no_relevant_results", True):
                    used_doc_retrieval = True

            if tc.name == "transfer_to_human_agents" and tool_result.ok:
                transfer_triggered = True
                if tool_result.data.get("escalation_id"):
                    escalation_id = str(tool_result.data["escalation_id"])

            if "retry_count" in tool_result.data:
                retry_counts.append(int(tool_result.data["retry_count"]))

            try:
                parsed_args = json.loads(tc.arguments_raw) if tc.arguments_raw.strip() else {}
                if not isinstance(parsed_args, dict):
                    parsed_args = {"raw": tc.arguments_raw}
            except json.JSONDecodeError:
                parsed_args = {"raw": tc.arguments_raw}

            summary_payload = self._compact_tool_summary(tc.name, tool_result.data)
            display_label = _TOOL_DISPLAY_LABELS.get(tc.name, tc.name)
            entry = ToolTraceEntry(
                step=step,
                tool_name=tc.name,
                tool_label=display_label,
                arguments=parsed_args,
                ok=tool_result.ok,
                error_code=tool_result.error_code,
                latency_ms=latency_ms,
                result_summary=summary_payload,
            )
            tool_trace.append(entry)
            self._emit(on_event, "tool_completed", label=display_label, entry=entry.model_dump())

            # Compact null fields in tool JSON sent to the LLM to reduce token bloat
            compact_envelope = _strip_nulls(tool_result.model_dump())
            serialized_tool_content = json.dumps(compact_envelope)
            self.session_repo.add_message(
                session_id=session_id,
                turn_id=turn_id,
                role="tool",
                content=serialized_tool_content,
                tool_calls=[{"id": tc.id, "name": tc.name, "arguments": parsed_args}],
                trace_id=trace_id,
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": serialized_tool_content,
                }
            )

        # If customer was newly verified during this step, hydrate workflows, reconciliation,
        # escalations & prior context into system[0]
        if ctx.customer_id and ctx.customer_id != hydrated_customer_id:
            sys_prompt, newly_reconciled = self._hydrate_customer_context(
                customer_id=ctx.customer_id,
                current_session_id=session_id,
                turn_id=turn_id,
            )
            messages[0] = {"role": "system", "content": sys_prompt}
            hydrated_customer_id = ctx.customer_id
            if newly_reconciled:
                reconciled_payments.extend(newly_reconciled)
                self._emit(on_event, "reconciled_on_return", reconciled_payments=newly_reconciled)

        return {
            "messages": messages,
            "pending_tool_calls": [],
            "tool_trace": tool_trace,
            "retry_counts": retry_counts,
            "reconciled_payments": reconciled_payments,
            "used_doc_retrieval": used_doc_retrieval,
            "transfer_triggered": transfer_triggered,
            "escalation_id": escalation_id,
            "hydrated_customer_id": hydrated_customer_id,
        }

    def _node_verify_grounding(
        self, state: AgentGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Validate draft citations against the turn's retrieved chunks and expand canonical labels."""
        ctx, _ = self._get_runtime(config)
        draft = (state["draft_content"] or "").strip()
        grounding = validate_and_expand_citations(
            draft,
            ctx.citation_registry,
            require_citation=state["used_doc_retrieval"],
            strip_invalid=False,
        )

        if not grounding.is_valid:
            if not state["grounding_correction_attempted"] and state["step"] < self.max_steps:
                return {
                    "needs_citation_correction": True,
                    "grounding_invalid_ids": list(grounding.invalid_ids),
                    "grounding_missing_citations": grounding.missing_citations,
                }

            # Fallback: strip unverified tags and log warning
            fallback = validate_and_expand_citations(
                draft,
                ctx.citation_registry,
                require_citation=False,
                strip_invalid=True,
            )
            log_event(
                self.logger,
                "grounding_warning",
                level=logging.WARNING,
                trace_id=state["trace_id"],
                session_id=state["session_id"],
                turn_id=state["turn_id"],
                customer_id=ctx.customer_id,
                invalid_ids=grounding.invalid_ids,
                missing_citations=grounding.missing_citations,
            )
            return {
                "needs_citation_correction": False,
                "grounding_valid": False,
                "final_reply": fallback.expanded_text,
                "final_citations": list(fallback.citations),
            }

        return {
            "needs_citation_correction": False,
            "final_reply": grounding.expanded_text,
            "final_citations": list(grounding.citations),
        }

    def _node_citation_correction(
        self, state: AgentGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Append one deterministic citation-correction instruction for the LLM to rewrite."""
        ctx, on_event = self._get_runtime(config)
        self._emit(on_event, "step_status", step=state["step"], label="Verifying source citations…")

        messages = list(state["messages"])
        draft = (state["draft_content"] or "").strip()
        messages.append({"role": "assistant", "content": draft})

        available = ", ".join(f"[{cid}]" for cid in ctx.citation_registry.available_ids)
        problems: list[str] = []
        if state["grounding_invalid_ids"]:
            bad = ", ".join(f"[{cid}]" for cid in state["grounding_invalid_ids"])
            problems.append(f"You cited non-existent source ID(s): {bad}.")
        if state["grounding_missing_citations"]:
            problems.append(
                "You answered using retrieved support documents without inline citations."
            )

        messages.append(
            {
                "role": "user",
                "content": (
                    "[SYSTEM CITATION CORRECTION REQUIRED] "
                    + " ".join(problems)
                    + f" Rewrite your previous answer using ONLY valid citation tags from: {available}."
                ),
            }
        )

        return {
            "messages": messages,
            "grounding_correction_attempted": True,
            "needs_citation_correction": False,
        }

    def _node_max_steps_fallback(
        self, state: AgentGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Log step-limit exhaustion and produce a clean fallback response."""
        ctx, _ = self._get_runtime(config)
        log_event(
            self.logger,
            "max_steps_exceeded",
            level=logging.WARNING,
            trace_id=state["trace_id"],
            session_id=state["session_id"],
            turn_id=state["turn_id"],
            customer_id=ctx.customer_id,
            max_steps=self.max_steps,
        )
        return {
            "final_reply": (
                "I was unable to complete that request within the processing step limit. "
                "Please restate your request or ask to be transferred to a human agent."
            )
        }

    def _node_finalize_turn(
        self, state: AgentGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Enforce transfer notices, persist assistant reply, emit structured metrics, and build TurnResult."""
        ctx, on_event = self._get_runtime(config)
        session_id = state["session_id"]
        turn_id = state["turn_id"]
        trace_id = state["trace_id"]
        tool_trace = state["tool_trace"]
        final_citations = state["final_citations"]
        reconciled_payments = state["reconciled_payments"]
        escalation_id = state["escalation_id"]
        degraded = state["degraded"]

        final_reply = state["final_reply"] or ""
        if state["transfer_triggered"]:
            if escalation_id and escalation_id not in final_reply:
                final_reply = f"{final_reply}\n\nEscalation Reference: {escalation_id}".strip()
            if TRANSFER_NOTICE not in final_reply:
                final_reply = f"{final_reply}\n\n{TRANSFER_NOTICE}".strip()

        # Fetch latest workflow state for bound customer (active first, otherwise most recent)
        workflow_state_dict: dict[str, Any] | None = None
        if ctx.customer_id is not None:
            active_wf = self.workflow_repo.get_active_for_customer(ctx.customer_id)
            if active_wf is not None:
                workflow_state_dict = active_wf.model_dump()
            else:
                all_wfs = self.workflow_repo.list_by_customer(ctx.customer_id)
                if all_wfs:
                    workflow_state_dict = all_wfs[0].model_dump()

        self.session_repo.add_message(
            session_id=session_id,
            turn_id=turn_id,
            role="assistant",
            content=final_reply,
            tool_calls=[t.model_dump() for t in tool_trace] if tool_trace else None,
            citations=[c.model_dump() for c in final_citations] if final_citations else None,
            trace_id=trace_id,
        )

        total_latency_ms = round((time.perf_counter() - state["turn_start"]) * 1000.0, 2)
        usage_accum = state["usage_accum"]
        saw_usage = state["saw_usage"]
        log_event(
            self.logger,
            "turn_completed",
            trace_id=trace_id,
            session_id=session_id,
            turn_id=turn_id,
            customer_id=ctx.customer_id,
            steps_used=state["step"],
            tool_names=[t.tool_name for t in tool_trace],
            tool_executions=[
                {
                    "step": t.step,
                    "tool": t.tool_name,
                    "ok": t.ok,
                    "error_code": t.error_code,
                    "latency_ms": t.latency_ms,
                }
                for t in tool_trace
            ],
            retry_counts=state["retry_counts"],
            circuit_state=self.payment_gateway.circuit_state.value,
            grounding_valid=state["grounding_valid"],
            citation_count=len(final_citations),
            reconciled_count=len(reconciled_payments),
            escalation_id=escalation_id,
            degraded=degraded,
            total_latency_ms=total_latency_ms,
            token_usage=usage_accum.model_dump() if saw_usage else None,
        )

        result = TurnResult(
            session_id=session_id,
            turn_id=turn_id,
            trace_id=trace_id,
            customer_id=ctx.customer_id,
            reply=final_reply,
            citations=final_citations,
            workflow_state=workflow_state_dict,
            tool_trace=tool_trace,
            usage=usage_accum if saw_usage else None,
            steps_used=state["step"],
            grounding_valid=state["grounding_valid"],
            grounding_correction_attempted=state["grounding_correction_attempted"],
            degraded=degraded,
            reconciled_payments=reconciled_payments,
            escalation_id=escalation_id,
        )
        self._emit(on_event, "turn_completed", result=result.model_dump())
        return {"final_reply": final_reply, "result": result}

    # ------------------------------------------------------------------
    # LangGraph Conditional Routers
    # ------------------------------------------------------------------

    @staticmethod
    def _route_after_model(
        state: AgentGraphState,
    ) -> Literal["execute_tools", "verify_grounding", "finalize_turn"]:
        if state["degraded"]:
            return "finalize_turn"
        if state["pending_tool_calls"]:
            return "execute_tools"
        return "verify_grounding"

    def _route_after_tools(
        self, state: AgentGraphState
    ) -> Literal["call_model", "max_steps_fallback"]:
        if state["step"] >= self.max_steps:
            return "max_steps_fallback"
        return "call_model"

    @staticmethod
    def _route_after_grounding(
        state: AgentGraphState,
    ) -> Literal["citation_correction", "finalize_turn"]:
        if state["needs_citation_correction"]:
            return "citation_correction"
        return "finalize_turn"

    # ------------------------------------------------------------------
    # Public Entry Point
    # ------------------------------------------------------------------

    def handle_turn(
        self,
        *,
        session_id: str,
        user_message: str,
        on_event: ProgressCallback | None = None,
    ) -> TurnResult:
        """Execute a single customer turn through the compiled LangGraph StateGraph."""
        session = self.session_repo.get(session_id)
        if session is None:
            raise KeyError(f"Session {session_id} not found")

        turn_id = f"turn_{uuid.uuid4().hex[:10]}"
        trace_id = f"trace_{uuid.uuid4().hex[:12]}"
        ctx = ToolContext(
            session_id=session_id,
            turn_id=turn_id,
            trace_id=trace_id,
            customer_id=session.customer_id,
        )

        initial_state: AgentGraphState = {
            "session_id": session_id,
            "turn_id": turn_id,
            "trace_id": trace_id,
            "user_message": user_message,
            "turn_start": time.perf_counter(),
            "messages": [],
            "hydrated_customer_id": None,
            "reconciled_payments": [],
            "step": 0,
            "pending_tool_calls": [],
            "draft_content": None,
            "tool_trace": [],
            "used_doc_retrieval": False,
            "transfer_triggered": False,
            "escalation_id": None,
            "retry_counts": [],
            "usage_accum": TokenUsage(),
            "saw_usage": False,
            "grounding_correction_attempted": False,
            "grounding_valid": True,
            "needs_citation_correction": False,
            "grounding_invalid_ids": [],
            "grounding_missing_citations": False,
            "degraded": False,
            "final_reply": None,
            "final_citations": [],
            "result": None,
        }

        config: RunnableConfig = {
            "recursion_limit": max(30, self.max_steps * 3 + 6),
            "configurable": {
                "ctx": ctx,
                "on_event": on_event,
            },
        }
        final_state = self._graph.invoke(initial_state, config=config)
        result = final_state["result"]
        assert result is not None
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _hydrate_customer_context(
        self,
        *,
        customer_id: str,
        current_session_id: str,
        turn_id: str,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Reconcile any settled split-brain payments and build the single leading system prompt."""
        reconciled = self.billing_service.reconcile_pending_workflows(
            customer_id,
            session_id=current_session_id,
            turn_id=turn_id,
        )
        sections = [build_system_prompt(self.billing_service.reference_date)]

        rec_prompt = build_reconciled_payments_prompt(customer_id, reconciled)
        if rec_prompt:
            sections.append(rec_prompt)

        active_wfs = self.workflow_repo.list_active_for_customer(customer_id)
        wf_prompt = build_workflow_hydration_prompt(customer_id, active_wfs)
        if wf_prompt:
            sections.append(wf_prompt)

        open_escs = self.escalation_repo.list_open_for_customer(customer_id)
        esc_prompt = build_open_escalations_prompt(customer_id, open_escs)
        if esc_prompt:
            sections.append(esc_prompt)

        prior_sid, prior_msgs = self.session_repo.get_recent_prior_exchanges(
            customer_id, exclude_session_id=current_session_id, limit_messages=4
        )
        prior_prompt = build_prior_session_context_prompt(customer_id, prior_sid, prior_msgs)
        if prior_prompt:
            sections.append(prior_prompt)

        return "\n\n".join(sections), reconciled

    @staticmethod
    def _build_degraded_reply(tool_trace: list[ToolTraceEntry]) -> str:
        """Build a factual fallback reply if the LLM fails mid-turn, surfacing any committed actions."""
        completed_notes: list[str] = []
        for entry in tool_trace:
            if not entry.ok:
                continue
            data = entry.result_summary
            if entry.tool_name == "confirm_and_make_payment":
                bill_id = data.get("bill_id", "your bill")
                amount = data.get("amount_paid")
                amt_str = f"${float(amount):.2f}" if amount is not None else "the requested amount"
                pm = data.get("payment_method") or {}
                pm_str = (
                    f" using {pm.get('method_type', 'payment method')} {pm.get('masked_account', '')}".strip()
                    if isinstance(pm, dict) and pm.get("masked_account")
                    else ""
                )
                pm_clause = f" {pm_str}" if pm_str else ""
                receipt = data.get("receipt_id")
                rcpt_clause = f" (receipt `{receipt}`)" if receipt else ""
                completed_notes.append(
                    f"Your payment of **{amt_str}** for bill **{bill_id}**{pm_clause} "
                    f"succeeded{rcpt_clause} and has been verified as **Paid**."
                )
            elif entry.tool_name == "send_payment_request":
                bill_id = data.get("bill_id", "your bill")
                total_due = data.get("total_due")
                amt_str = f"${float(total_due):.2f}" if total_due is not None else ""
                due_date = data.get("due_date", "")
                pm = data.get("payment_method") or {}
                pm_str = (
                    f" via {pm.get('method_type', 'payment method')} {pm.get('masked_account', '')}".strip()
                    if isinstance(pm, dict) and pm.get("masked_account")
                    else ""
                )
                pm_clause = f" {pm_str}" if pm_str else ""
                completed_notes.append(
                    f"A payment request for bill **{bill_id}** ({amt_str}, due {due_date}){pm_clause} "
                    "has been created and is awaiting your confirmation in your next message."
                )
            elif entry.tool_name == "cancel_payment_request":
                bill_id = data.get("bill_id", "your bill")
                completed_notes.append(
                    f"Your pending payment request for bill **{bill_id}** was cancelled "
                    "and the bill status has been reverted to **Overdue**."
                )
            elif entry.tool_name == "resume_line":
                line_id = data.get("line_id", "your line")
                completed_notes.append(
                    f"Line **{line_id}** has been resumed (**Active**). "
                    "Please reboot your device now to restore cellular service."
                )
            elif entry.tool_name == "transfer_to_human_agents":
                esc_id = data.get("escalation_id")
                ref = f" (ticket `{esc_id}`)" if esc_id else ""
                completed_notes.append(f"Your request has been escalated to a human agent{ref}.")

        if completed_notes:
            summary = "\n".join(f"- {note}" for note in completed_notes)
            return (
                "Your requested action completed before our AI response service encountered "
                "a brief upstream interruption:\n\n"
                f"{summary}\n\n"
                "You do not need to repeat any completed action above. Please reply if you need anything else."
            )

        return (
            "I'm sorry, our AI support service is temporarily unavailable. "
            "Your conversation and any pending account requests have been safely saved—"
            "please try sending your message again shortly."
        )

    @staticmethod
    def _compact_tool_summary(tool_name: str, data: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "search_support_docs":
            return {
                "query": data.get("query"),
                "chunk_count": data.get("chunk_count", 0),
                "no_relevant_results": data.get("no_relevant_results", False),
                "citation_ids": [c.get("citation_id") for c in data.get("chunks", [])],
            }
        return data
