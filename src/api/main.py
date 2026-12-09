"""FastAPI application factory, lifespan bootstrapping, REST & SSE routes, and Web Chat UI."""

from __future__ import annotations

import json
import queue
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse

from src.agent.llm import LLMClient, OpenAICompatibleLLMClient, ScriptedLLMClient
from src.agent.orchestrator import AgentOrchestrator
from src.agent.tools import ToolRegistry
from src.api.schemas import (
    AdminStateResponse,
    ClockConfigRequest,
    ClockConfigResponse,
    CreateSessionResponse,
    FaultConfigRequest,
    FaultConfigResponse,
    HealthResponse,
    ResetResponse,
    SendMessageRequest,
    SendMessageResponse,
    SessionDetailResponse,
    SessionListResponse,
    SessionSummary,
)
from src.config import Settings, get_settings
from src.db.repositories import (
    BillRepository,
    CustomerRepository,
    Database,
    EscalationRepository,
    GatewayLedgerRepository,
    LineRepository,
    PaymentAttemptRepository,
    PlanRepository,
    SessionRepository,
    WorkflowRepository,
)
from src.db.seed_db import reset_database, seed_database
from src.retrieval.index import BM25Retriever
from src.services.account_service import AccountService
from src.services.billing_service import BillingService
from src.services.payment_gateway import FaultMode, SimulatedPaymentGateway
from src.services.policy_guard import _is_payment_method_expired

STATIC_DIR = Path(__file__).with_name("static")


@dataclass
class AppContainer:
    settings: Settings
    db: Database
    retriever: BM25Retriever
    customer_repo: CustomerRepository
    line_repo: LineRepository
    bill_repo: BillRepository
    ledger_repo: GatewayLedgerRepository
    session_repo: SessionRepository
    workflow_repo: WorkflowRepository
    escalation_repo: EscalationRepository
    payment_gateway: SimulatedPaymentGateway
    billing_service: BillingService
    orchestrator: AgentOrchestrator


def build_container(
    settings: Settings,
    *,
    llm_client: LLMClient | None = None,
) -> AppContainer:
    """Seed SQLite idempotently, build BM25 index, and wire services & orchestrator."""
    seed_database(settings.db_path, settings.db_toml_path)
    db = Database(settings.db_path)

    customer_repo = CustomerRepository(db)
    plan_repo = PlanRepository(db)
    line_repo = LineRepository(db)
    bill_repo = BillRepository(db)
    session_repo = SessionRepository(db)
    workflow_repo = WorkflowRepository(db)
    attempt_repo = PaymentAttemptRepository(db)
    ledger_repo = GatewayLedgerRepository(db)
    escalation_repo = EscalationRepository(db)

    retriever = BM25Retriever.from_files(
        [settings.tech_support_manual_path, settings.main_policy_path]
    )
    account_service = AccountService(
        customer_repo, line_repo, bill_repo, workflow_repo, plan_repo=plan_repo
    )
    payment_gateway = SimulatedPaymentGateway(
        ledger_repo,
        fault_mode=FaultMode(settings.payment_fault_mode),
        transient_failures=settings.payment_transient_failures,
        retry_max_attempts=settings.payment_retry_max_attempts,
        retry_base_delay_seconds=settings.payment_retry_base_delay_seconds,
        circuit_failure_threshold=settings.payment_circuit_failure_threshold,
        circuit_cooldown_seconds=settings.payment_circuit_cooldown_seconds,
    )
    billing_service = BillingService(
        db=db,
        bill_repo=bill_repo,
        line_repo=line_repo,
        workflow_repo=workflow_repo,
        attempt_repo=attempt_repo,
        payment_gateway=payment_gateway,
        reference_date=settings.reference_date,
        customer_repo=customer_repo,
        clock_mode=settings.reference_date_mode,
    )

    resolved_llm: LLMClient
    if llm_client is not None:
        resolved_llm = llm_client
    elif settings.llm_mode == "openai":
        resolved_llm = OpenAICompatibleLLMClient(
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    else:
        resolved_llm = ScriptedLLMClient()

    tool_registry = ToolRegistry(
        account_service=account_service,
        billing_service=billing_service,
        retriever=retriever,
        escalation_repo=escalation_repo,
    )
    orchestrator = AgentOrchestrator(
        llm_client=resolved_llm,
        tool_registry=tool_registry,
        session_repo=session_repo,
        workflow_repo=workflow_repo,
        payment_gateway=payment_gateway,
        billing_service=billing_service,
        escalation_repo=escalation_repo,
        max_steps=settings.max_agent_steps,
        max_history_messages=settings.max_history_messages,
    )
    return AppContainer(
        settings=settings,
        db=db,
        retriever=retriever,
        customer_repo=customer_repo,
        line_repo=line_repo,
        bill_repo=bill_repo,
        ledger_repo=ledger_repo,
        session_repo=session_repo,
        workflow_repo=workflow_repo,
        escalation_repo=escalation_repo,
        payment_gateway=payment_gateway,
        billing_service=billing_service,
        orchestrator=orchestrator,
    )


def create_app(
    settings: Settings | None = None,
    *,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    """Create a configured FastAPI application with lifespan-managed DB seeding and BM25 indexing."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.container = build_container(resolved_settings, llm_client=llm_client)
        yield

    app = FastAPI(
        title="Telecom AI Support Assistant",
        version="0.1.0",
        lifespan=lifespan,
    )

    def _container() -> AppContainer:
        return app.state.container

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def serve_web_ui() -> HTMLResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Web UI asset not found")
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))

    @app.post("/sessions", response_model=CreateSessionResponse, status_code=201)
    def create_session() -> CreateSessionResponse:
        session = _container().session_repo.create()
        return CreateSessionResponse(
            session_id=session.session_id,
            status=session.status,
            created_at=session.created_at,
        )

    @app.post("/sessions/{session_id}/messages", response_model=SendMessageResponse)
    def post_message(session_id: str, req: SendMessageRequest) -> SendMessageResponse:
        container = _container()
        if container.session_repo.get(session_id) is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        turn = container.orchestrator.handle_turn(
            session_id=session_id,
            user_message=req.message,
        )
        return SendMessageResponse(
            reply=turn.reply,
            customer_id=turn.customer_id,
            citations=turn.citations,
            workflow_state=turn.workflow_state,
            tool_trace=turn.tool_trace,
            trace_id=turn.trace_id,
            usage=turn.usage,
            steps_used=turn.steps_used,
            grounding_valid=turn.grounding_valid,
            grounding_correction_attempted=turn.grounding_correction_attempted,
            degraded=turn.degraded,
            reconciled_payments=turn.reconciled_payments,
            escalation_id=turn.escalation_id,
        )

    @app.post("/sessions/{session_id}/messages/stream")
    def post_message_stream(session_id: str, req: SendMessageRequest) -> StreamingResponse:
        """Process a customer turn and stream real-time SSE progress events + final result."""
        container = _container()
        if container.session_repo.get(session_id) is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

        event_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def _worker() -> None:
            try:
                container.orchestrator.handle_turn(
                    session_id=session_id,
                    user_message=req.message,
                    on_event=event_queue.put,
                )
            except Exception as exc:
                event_queue.put({"type": "error", "message": str(exc)})
            finally:
                event_queue.put(None)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        def _event_generator() -> Iterator[str]:
            while True:
                item = event_queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"
            thread.join(timeout=1.0)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/sessions", response_model=SessionListResponse)
    def list_sessions(
        customer_id: str | None = Query(default=None, description="Optional customer ID filter"),
        limit: int = Query(default=20, ge=1, le=100, description="Max sessions to return"),
    ) -> SessionListResponse:
        container = _container()
        rows = container.session_repo.list_recent(customer_id=customer_id, limit=limit)
        summaries: list[SessionSummary] = []
        for row in rows:
            active_wf_state: str | None = None
            active_wf_bill: str | None = None
            cid = row.get("customer_id")
            if cid:
                active_wf = container.workflow_repo.get_active_for_customer(cid)
                if active_wf is not None:
                    active_wf_state = active_wf.state
                    bill_val = active_wf.payload.get("bill_id")
                    active_wf_bill = str(bill_val) if bill_val is not None else None
            summaries.append(
                SessionSummary(
                    session_id=row["session_id"],
                    customer_id=cid,
                    status=row["status"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    message_count=row["message_count"],
                    last_user_message=row["last_user_message"],
                    active_workflow_state=active_wf_state,
                    active_workflow_bill_id=active_wf_bill,
                )
            )
        return SessionListResponse(sessions=summaries)

    @app.get("/sessions/{session_id}", response_model=SessionDetailResponse)
    def get_session(session_id: str) -> SessionDetailResponse:
        container = _container()
        session = container.session_repo.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        messages = container.session_repo.list_messages(session_id)
        active_wfs = (
            container.workflow_repo.list_active_for_customer(session.customer_id)
            if session.customer_id
            else []
        )
        open_escs = (
            container.escalation_repo.list_open_for_customer(session.customer_id)
            if session.customer_id
            else []
        )
        return SessionDetailResponse(
            session_id=session.session_id,
            customer_id=session.customer_id,
            status=session.status,
            created_at=session.created_at,
            updated_at=session.updated_at,
            messages=[m.model_dump() for m in messages],
            active_workflows=[wf.model_dump() for wf in active_wfs],
            open_escalations=[e.model_dump() for e in open_escs],
        )

    def _compute_clock_effects(
        container: AppContainer,
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """Compute which contracts and payment methods are expired as of the active clock."""
        ref_date = container.billing_service.reference_date
        expired_contracts: list[dict[str, str]] = []
        for line in container.line_repo.list_all():
            if not line.contract_end_date:
                continue
            try:
                end_date = date.fromisoformat(line.contract_end_date)
            except ValueError:
                end_date = None
            if end_date is None or end_date < ref_date:
                expired_contracts.append(
                    {
                        "line_id": line.line_id,
                        "customer_id": line.customer_id,
                        "status": line.status,
                        "contract_end_date": line.contract_end_date,
                    }
                )

        expired_pms: list[dict[str, str]] = []
        for cust in container.customer_repo.list_all():
            for pm in cust.payment_methods:
                if _is_payment_method_expired(pm.expiration_date, ref_date):
                    expired_pms.append(
                        {
                            "customer_id": cust.customer_id,
                            "method_type": pm.method_type,
                            "masked_account": f"****{pm.account_number_last_4}",
                            "expiration_date": pm.expiration_date,
                        }
                    )
        return expired_contracts, expired_pms

    @app.get("/admin/state", response_model=AdminStateResponse)
    def get_admin_state() -> AdminStateResponse:
        """Read-only Glass-Box inspector snapshot: clock, local bills, external ledger, workflows & escalations."""
        container = _container()
        expired_contracts, expired_pms = _compute_clock_effects(container)
        bills = [
            {
                "bill_id": b.bill_id,
                "customer_id": b.customer_id,
                "status": b.status,
                "total_due": b.total_due,
                "due_date": b.due_date,
            }
            for b in container.bill_repo.list_all()
        ]
        ledger = [entry.model_dump() for entry in container.ledger_repo.list_all()]
        active_wfs = [wf.model_dump() for wf in container.workflow_repo.list_active()]
        escalations = [esc.model_dump() for esc in container.escalation_repo.list_recent(limit=20)]
        return AdminStateResponse(
            reference_date=container.billing_service.reference_date.isoformat(),
            clock_mode=container.billing_service.clock_mode,
            llm_mode=container.settings.llm_mode,
            fault_mode=container.payment_gateway.fault_mode.value,
            circuit_state=container.payment_gateway.circuit_state.value,
            expired_contracts=expired_contracts,
            expired_payment_methods=expired_pms,
            bills=bills,
            gateway_ledger=ledger,
            active_workflows=active_wfs,
            escalations=escalations,
        )

    @app.post("/admin/clock", response_model=ClockConfigResponse)
    def configure_clock(req: ClockConfigRequest) -> ClockConfigResponse:
        """Adjust the runtime reference date for live demos (fixed ISO date or live system clock)."""
        container = _container()
        raw_date = (req.reference_date or "").strip()
        if req.mode == "system" or raw_date.lower() in {"today", "system", "now"}:
            active_date = container.billing_service.configure_clock(mode="system")
        elif raw_date:
            try:
                parsed = date.fromisoformat(raw_date)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid reference_date; use YYYY-MM-DD or 'today'.",
                ) from exc
            active_date = container.billing_service.configure_clock(
                reference_date=parsed, mode="fixed"
            )
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide reference_date (YYYY-MM-DD or 'today') or mode='system'.",
            )

        expired_contracts, expired_pms = _compute_clock_effects(container)
        return ClockConfigResponse(
            reference_date=active_date.isoformat(),
            clock_mode=container.billing_service.clock_mode,
            expired_contracts=expired_contracts,
            expired_payment_methods=expired_pms,
        )

    @app.post("/admin/faults", response_model=FaultConfigResponse)
    def configure_faults(req: FaultConfigRequest) -> FaultConfigResponse:
        gateway = _container().payment_gateway
        gateway.configure_fault(
            req.fault_mode,
            transient_failures=req.transient_failures,
            reset_circuit=req.reset_circuit,
        )
        return FaultConfigResponse(
            fault_mode=gateway.fault_mode.value,
            circuit_state=gateway.circuit_state.value,
        )

    @app.post("/admin/reset", response_model=ResetResponse)
    def reset_demo_state() -> ResetResponse:
        """Atomically wipe sessions/workflows/ledger/escalations, re-seed DB, and restore baseline clock."""
        container = _container()
        counts = reset_database(container.settings.db_path, container.settings.db_toml_path)
        container.payment_gateway.configure_fault(FaultMode.NONE, reset_circuit=True)
        active_date = container.billing_service.configure_clock(
            reference_date=container.settings.reference_date,
            mode=container.settings.reference_date_mode,
        )
        return ResetResponse(
            status="reset",
            seeded_counts=counts,
            fault_mode=container.payment_gateway.fault_mode.value,
            circuit_state=container.payment_gateway.circuit_state.value,
            reference_date=active_date.isoformat(),
            clock_mode=container.billing_service.clock_mode,
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        container = _container()
        db_ok = container.db.health_check()
        return HealthResponse(
            status="ok" if db_ok else "degraded",
            db_ok=db_ok,
            retrieval_chunk_count=container.retriever.chunk_count,
            reference_date=container.billing_service.reference_date.isoformat(),
            clock_mode=container.billing_service.clock_mode,
            circuit_state=container.payment_gateway.circuit_state.value,
            fault_mode=container.payment_gateway.fault_mode.value,
            llm_mode=container.settings.llm_mode,
        )

    return app


app = create_app()
