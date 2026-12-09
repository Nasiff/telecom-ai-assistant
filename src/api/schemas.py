"""Pydantic request and response schemas for the FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.agent.llm import TokenUsage
from src.agent.orchestrator import ToolTraceEntry
from src.retrieval.grounding import CitationReference


class CreateSessionResponse(BaseModel):
    session_id: str
    status: str
    created_at: str


class SendMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Customer message text")


class SendMessageResponse(BaseModel):
    reply: str
    customer_id: str | None = None
    citations: list[CitationReference] = Field(default_factory=list)
    workflow_state: dict[str, Any] | None = None
    tool_trace: list[ToolTraceEntry] = Field(default_factory=list)
    trace_id: str
    usage: TokenUsage | None = None
    steps_used: int = 0
    grounding_valid: bool = True
    grounding_correction_attempted: bool = False
    degraded: bool = False
    reconciled_payments: list[dict[str, Any]] = Field(default_factory=list)
    escalation_id: str | None = None


class SessionSummary(BaseModel):
    session_id: str
    customer_id: str | None = None
    status: str
    created_at: str
    updated_at: str
    message_count: int = 0
    last_user_message: str | None = None
    active_workflow_state: str | None = None
    active_workflow_bill_id: str | None = None


class SessionListResponse(BaseModel):
    sessions: list[SessionSummary] = Field(default_factory=list)


class SessionDetailResponse(BaseModel):
    session_id: str
    customer_id: str | None = None
    status: str
    created_at: str
    updated_at: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    active_workflows: list[dict[str, Any]] = Field(default_factory=list)
    open_escalations: list[dict[str, Any]] = Field(default_factory=list)


class FaultConfigRequest(BaseModel):
    fault_mode: Literal["NONE", "TRANSIENT_503", "HARD_OUTAGE", "TIMEOUT_AFTER_COMMIT"]
    transient_failures: int | None = Field(default=None, ge=0, le=10)
    reset_circuit: bool = False


class FaultConfigResponse(BaseModel):
    fault_mode: str
    circuit_state: str


class ClockConfigRequest(BaseModel):
    reference_date: str | None = Field(
        default=None,
        description="ISO date YYYY-MM-DD, or 'today'/'system' to follow live wall-clock date",
    )
    mode: Literal["fixed", "system"] | None = None


class ClockConfigResponse(BaseModel):
    reference_date: str
    clock_mode: Literal["fixed", "system"]
    expired_contracts: list[dict[str, str]] = Field(default_factory=list)
    expired_payment_methods: list[dict[str, str]] = Field(default_factory=list)


class ResetResponse(BaseModel):
    status: str
    seeded_counts: dict[str, int]
    fault_mode: str
    circuit_state: str
    reference_date: str
    clock_mode: str = "fixed"


class HealthResponse(BaseModel):
    status: str
    db_ok: bool
    retrieval_chunk_count: int
    reference_date: str
    clock_mode: str = "fixed"
    circuit_state: str
    fault_mode: str
    llm_mode: str


class AdminStateResponse(BaseModel):
    reference_date: str
    clock_mode: str = "fixed"
    llm_mode: str
    fault_mode: str
    circuit_state: str
    expired_contracts: list[dict[str, str]] = Field(default_factory=list)
    expired_payment_methods: list[dict[str, str]] = Field(default_factory=list)
    bills: list[dict[str, Any]] = Field(default_factory=list)
    gateway_ledger: list[dict[str, Any]] = Field(default_factory=list)
    active_workflows: list[dict[str, Any]] = Field(default_factory=list)
    escalations: list[dict[str, Any]] = Field(default_factory=list)
