"""Tests for Tier 1 CX upgrades: Glass-Box UI, SSE stream, payment methods, auto-reconciliation, escalations & normalization."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient

from src.agent.llm import LLMResponse, ScriptedLLMClient, TokenUsage, ToolCall
from src.agent.tools import TRANSFER_NOTICE
from src.api.main import create_app
from src.config import Settings
from src.db.repositories import (
    BillRepository,
    Database,
    EscalationRepository,
    GatewayLedgerRepository,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


def _tc(name: str, args: dict, cid: str = "c1") -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCall(id=cid, name=name, arguments_raw=json.dumps(args))],
        usage=TokenUsage(prompt_tokens=90, completion_tokens=20, total_tokens=110),
    )


def _reply(text: str) -> LLMResponse:
    return LLMResponse(
        content=text,
        tool_calls=[],
        usage=TokenUsage(prompt_tokens=110, completion_tokens=35, total_tokens=145),
    )


def _settings(db_path: Path, **overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "LLM_MODE": "mock",
        "REFERENCE_DATE": date(2025, 2, 25),
        "DB_PATH": db_path,
        "DATA_DIR": DATA_DIR,
        "PAYMENT_FAULT_MODE": "NONE",
        "PAYMENT_TRANSIENT_FAILURES": 2,
        "PAYMENT_RETRY_MAX_ATTEMPTS": 3,
        "PAYMENT_RETRY_BASE_DELAY_SECONDS": 0.001,
        "PAYMENT_CIRCUIT_FAILURE_THRESHOLD": 3,
        "PAYMENT_CIRCUIT_COOLDOWN_SECONDS": 0.05,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_forgiving_dob_name_and_us_phone_normalization(tmp_path: Path) -> None:
    db_path = tmp_path / "norm.db"
    llm = ScriptedLLMClient(
        [
            # Session 1: Natural US DOB format + messy spacing in name
            _tc("lookup_customer", {"full_name": "  sarah   johnson ", "date_of_birth": "11/22/1990"}, "c1"),
            _reply("Verified Sarah Johnson!"),
            # Session 2: Month-name DOB
            _tc("lookup_customer", {"full_name": "Sarah Johnson", "date_of_birth": "Nov 22, 1990"}, "c2"),
            _reply("Verified Sarah Johnson again!"),
            # Session 3: Phone number with US +1 prefix & formatting
            _tc("lookup_customer", {"phone_number": "+1 (555) 123-2004"}, "c3"),
            _tc("get_line_details", {"phone_number": "+1 555-123-2004"}, "c4"),
            _reply("Found line L1004 for Sarah Johnson."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        for msg in ("Sarah 11/22/1990", "Sarah Nov 22, 1990"):
            sid = client.post("/sessions").json()["session_id"]
            r = client.post(f"/sessions/{sid}/messages", json={"message": msg}).json()
            assert r["tool_trace"][0]["ok"] is True
            assert r["customer_id"] == "C1002"

        sid3 = client.post("/sessions").json()["session_id"]
        r3 = client.post(f"/sessions/{sid3}/messages", json={"message": "+1 (555) 123-2004"}).json()
        assert r3["tool_trace"][0]["ok"] is True
        assert r3["tool_trace"][1]["ok"] is True
        assert r3["tool_trace"][1]["result_summary"]["lines"][0]["line_id"] == "L1004"


def test_payment_method_selection_switching_missing_and_expired_guardrails(tmp_path: Path) -> None:
    db_path = tmp_path / "pm.db"
    # C1002 switches from default Debit ****1234 to Credit ****5678 at confirmation
    llm = ScriptedLLMClient(
        [
            _tc("lookup_customer", {"customer_id": "C1002"}, "c1"),
            _tc("send_payment_request", {"bill_id": "B1005", "payment_method_last4": "9999"}, "c2"),
            _tc("send_payment_request", {"bill_id": "B1005"}, "c3"),
            _reply("Ready to pay B1005 ($425.00) with Debit Card ****1234. Confirm?"),
            _tc("confirm_and_make_payment", {"bill_id": "B1005", "payment_method_last4": "5678"}, "c4"),
            _reply("Paid B1005 using Credit Card ****5678!"),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        sid = client.post("/sessions").json()["session_id"]
        r1 = client.post(f"/sessions/{sid}/messages", json={"message": "C1002 pay B1005"}).json()
        # Unknown card rejected cleanly
        assert r1["tool_trace"][1]["ok"] is False
        assert r1["tool_trace"][1]["error_code"] == "POLICY_VIOLATION"
        # Default card selected
        assert r1["tool_trace"][2]["ok"] is True
        assert r1["tool_trace"][2]["result_summary"]["payment_method"]["masked_account"] == "****1234"
        assert len(r1["workflow_state"]["payload"]["available_payment_methods"]) == 2

        r2 = client.post(f"/sessions/{sid}/messages", json={"message": "Confirm using 5678"}).json()
        assert r2["tool_trace"][0]["ok"] is True
        assert r2["tool_trace"][0]["result_summary"]["payment_method"]["masked_account"] == "****5678"
        assert r2["workflow_state"]["payload"]["payment_method"]["method_type"] == "Credit Card"

    # Missing payment method (C1004) & Expired payment method (C1003 after 06/2025)
    db = Database(db_path)
    with db.begin_immediate() as conn:
        conn.execute(
            """
            INSERT INTO bills (
                bill_id, customer_id, period_start, period_end,
                issue_date, due_date, total_due, line_items_json, status
            ) VALUES
                ('B9404', 'C1004', '2025-01-01', '2025-01-31', '2025-01-05', '2025-01-19', 40.0, '[]', 'Overdue'),
                ('B9303', 'C1003', '2025-07-01', '2025-07-31', '2025-07-05', '2025-07-19', 65.0, '[]', 'Overdue')
            """
        )

    llm_missing = ScriptedLLMClient(
        [
            _tc("lookup_customer", {"customer_id": "C1004"}, "m1"),
            _tc("send_payment_request", {"bill_id": "B9404"}, "m2"),
            _reply("You do not have a payment method on file."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm_missing)) as client_m:
        sid = client_m.post("/sessions").json()["session_id"]
        r = client_m.post(f"/sessions/{sid}/messages", json={"message": "C1004 pay B9404"}).json()
        assert r["tool_trace"][1]["ok"] is False
        assert r["tool_trace"][1]["error_code"] == "POLICY_VIOLATION"
        assert BillRepository(db).get_by_id("B9404").status == "Overdue"

    llm_expired = ScriptedLLMClient(
        [
            _tc("lookup_customer", {"customer_id": "C1003"}, "e1"),
            _tc("send_payment_request", {"bill_id": "B9303"}, "e2"),
            _reply("Your PayPal ****5555 expired on 06/2025."),
        ]
    )
    with TestClient(
        create_app(_settings(db_path, REFERENCE_DATE=date(2025, 8, 1)), llm_client=llm_expired)
    ) as client_e:
        sid = client_e.post("/sessions").json()["session_id"]
        r = client_e.post(f"/sessions/{sid}/messages", json={"message": "C1003 pay B9303"}).json()
        assert r["tool_trace"][1]["ok"] is False
        assert r["tool_trace"][1]["error_code"] == "POLICY_VIOLATION"
        assert BillRepository(db).get_by_id("B9303").status == "Overdue"


def test_proactive_split_brain_auto_reconciliation_on_customer_return(tmp_path: Path) -> None:
    db_path = tmp_path / "autoreconcile.db"

    # Session 1: Trigger TIMEOUT_AFTER_COMMIT -> external ledger commits, local bill stays Awaiting Payment
    llm1 = ScriptedLLMClient(
        [
            _tc("lookup_customer", {"customer_id": "C1002"}, "c1"),
            _tc("send_payment_request", {"bill_id": "B1005"}, "c2"),
            _reply("Confirm $425.00 for B1005?"),
            _tc("confirm_and_make_payment", {"bill_id": "B1005"}, "c3"),
            _reply("Gateway timed out; your request is preserved."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm1)) as client1:
        sid1 = client1.post("/sessions").json()["session_id"]
        client1.post(f"/sessions/{sid1}/messages", json={"message": "C1002 pay B1005"})
        client1.post("/admin/faults", json={"fault_mode": "TIMEOUT_AFTER_COMMIT"})
        r_to = client1.post(f"/sessions/{sid1}/messages", json={"message": "Confirm"}).json()
        assert r_to["workflow_state"]["state"] == "FAILED_RETRYABLE"

    db = Database(db_path)
    assert GatewayLedgerRepository(db).count_entries("B1005") == 1
    assert BillRepository(db).get_by_id("B1005").status == "Awaiting Payment"

    # Session 2 (simulated restart, healthy gateway): Customer merely greets with C1002 (no retry tool call!)
    reconciled_prompt_seen = False

    def _check_reconcile_prompt(messages: list[dict], tools: list[dict]) -> LLMResponse:
        nonlocal reconciled_prompt_seen
        sys_text = str(messages[0].get("content", ""))
        if "PROACTIVELY RECONCILED PAYMENT(S) ON RETURN" in sys_text and "B1005" in sys_text:
            reconciled_prompt_seen = True
        return _reply(
            "Welcome back Sarah! Good news — your earlier $425.00 payment for B1005 went through "
            "and your bill is now Paid with zero double charge."
        )

    llm2 = ScriptedLLMClient(
        [
            _tc("lookup_customer", {"customer_id": "C1002"}, "c4"),
            _check_reconcile_prompt,
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm2)) as client2:
        sid2 = client2.post("/sessions").json()["session_id"]
        r_back = client2.post(f"/sessions/{sid2}/messages", json={"message": "Hi, I'm back (C1002)"}).json()
        assert reconciled_prompt_seen is True
        assert len(r_back["reconciled_payments"]) == 1
        assert r_back["reconciled_payments"][0]["bill_id"] == "B1005"
        assert r_back["reconciled_payments"][0]["bill_status"] == "Paid"
        assert r_back["workflow_state"]["state"] == "COMPLETED"
        assert r_back["workflow_state"]["payload"]["reconciled_on_return"] is True

    assert BillRepository(db).get_by_id("B1005").status == "Paid"
    assert GatewayLedgerRepository(db).count_entries("B1005") == 1


def test_persisted_escalation_ticket_and_hydration_on_return(tmp_path: Path) -> None:
    db_path = tmp_path / "esc.db"
    llm1 = ScriptedLLMClient(
        [
            _tc("lookup_customer", {"customer_id": "C1003"}, "e1"),
            _tc(
                "transfer_to_human_agents",
                {"reason": "Suspended account & disputed bill B1006", "summary_context": "C1003 L1009"},
                "e2",
            ),
            _reply("I'm transferring you to a specialist to review your account."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm1)) as client1:
        sid1 = client1.post("/sessions").json()["session_id"]
        r1 = client1.post(f"/sessions/{sid1}/messages", json={"message": "C1003 resume L1009"}).json()
        esc_id = r1["escalation_id"]
        assert esc_id is not None and esc_id.startswith("ESC-")
        assert esc_id in r1["reply"]
        assert TRANSFER_NOTICE in r1["reply"]

        sess_detail = client1.get(f"/sessions/{sid1}").json()
        assert len(sess_detail["open_escalations"]) == 1
        assert sess_detail["open_escalations"][0]["escalation_id"] == esc_id
        assert sess_detail["open_escalations"][0]["account_snapshot"]["customer_id"] == "C1003"

        admin = client1.get("/admin/state").json()
        assert len(admin["escalations"]) == 1
        assert admin["escalations"][0]["escalation_id"] == esc_id

    # Verify hydration on a new session
    esc_seen = False

    def _inspect_esc_hydration(messages: list[dict], tools: list[dict]) -> LLMResponse:
        nonlocal esc_seen
        sys_text = str(messages[0].get("content", ""))
        if "OPEN HUMAN ESCALATION TICKET(S)" in sys_text and esc_id in sys_text:
            esc_seen = True
        return _reply(f"Welcome back! Your escalation ticket {esc_id} is still open.")

    llm2 = ScriptedLLMClient(
        [
            _tc("lookup_customer", {"customer_id": "C1003"}, "e3"),
            _inspect_esc_hydration,
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm2)) as client2:
        sid2 = client2.post("/sessions").json()["session_id"]
        r2 = client2.post(f"/sessions/{sid2}/messages", json={"message": "Hi I'm C1003 checking on my ticket"}).json()
        assert esc_seen is True
        assert esc_id in r2["reply"]

    assert len(EscalationRepository(Database(db_path)).list_open_for_customer("C1003")) == 1


def test_web_ui_admin_state_citation_excerpt_and_sse_stream(tmp_path: Path) -> None:
    db_path = tmp_path / "ui_sse.db"
    llm = ScriptedLLMClient(
        [
            _tc("search_support_docs", {"query": "photos won't text MMS APN MMSC"}, "s1"),
            _reply("Reset your APN settings under Mobile Network and restart your phone [S1]."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        # 1. Web UI served cleanly at GET /
        ui = client.get("/")
        assert ui.status_code == 200
        assert "Telecom AI Support Assistant" in ui.text
        assert "Split-Brain Monitor" in ui.text

        # 2. Admin state inspector snapshot
        admin = client.get("/admin/state").json()
        assert admin["fault_mode"] == "NONE"
        assert admin["circuit_state"] == "CLOSED"
        assert len(admin["bills"]) == 6
        assert admin["gateway_ledger"] == []

        # 3. SSE streaming turn emits progress events + final result with citation excerpt
        sid = client.post("/sessions").json()["session_id"]
        with client.stream(
            "POST",
            f"/sessions/{sid}/messages/stream",
            json={"message": "My photos won't text"},
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            events = []
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))

        event_types = [e["type"] for e in events]
        assert "turn_started" in event_types
        assert "tool_started" in event_types
        assert "tool_completed" in event_types
        assert event_types[-1] == "turn_completed"

        completed_ev = next(e for e in events if e["type"] == "tool_completed")
        assert completed_ev["label"] == "Search support manual & policies"
        assert completed_ev["entry"]["tool_label"] == "Search support manual & policies"

        final_result = events[-1]["result"]
        assert len(final_result["citations"]) == 1
        assert final_result["citations"][0]["excerpt"] != ""
        assert "[tech_support_manual.md § " in final_result["reply"]


def test_admin_clock_endpoint_expiry_hints_prompt_and_reset(tmp_path: Path) -> None:
    """POST /admin/clock updates active clock, expiry hints, /health, LLM prompt, and resets cleanly."""
    from datetime import date

    db_path = tmp_path / "clock_demo.db"
    captured_system_prompts: list[str] = []

    class CapturingLLM(ScriptedLLMClient):
        def complete(self, messages, tools):
            captured_system_prompts.append(messages[0]["content"])
            return super().complete(messages, tools)

    llm = CapturingLLM([LLMResponse(content="Baseline check ok."), LLMResponse(content="Shifted check ok.")])
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        # 1. Baseline 2025-02-25: nothing expired
        state0 = client.get("/admin/state").json()
        assert state0["reference_date"] == "2025-02-25"
        assert state0["clock_mode"] == "fixed"
        assert state0["expired_contracts"] == []
        assert state0["expired_payment_methods"] == []

        sid = client.post("/sessions").json()["session_id"]
        client.post(f"/sessions/{sid}/messages", json={"message": "hello"})
        assert "Current system date: 2025-02-25" in captured_system_prompts[-1]

        # 2. Shift to 2025-08-01 -> C1003 PayPal (06/2025) expires; contracts still valid
        c1 = client.post("/admin/clock", json={"reference_date": "2025-08-01"})
        assert c1.status_code == 200
        body1 = c1.json()
        assert body1["reference_date"] == "2025-08-01"
        assert body1["clock_mode"] == "fixed"
        assert body1["expired_contracts"] == []
        assert any(
            pm["customer_id"] == "C1003" and pm["masked_account"] == "****5555"
            for pm in body1["expired_payment_methods"]
        )

        # 3. Shift to 2026-09-01 -> L1003 & L1009 contracts expired + /health + prompt updated
        c2 = client.post("/admin/clock", json={"reference_date": "2026-09-01"})
        assert c2.status_code == 200
        body2 = c2.json()
        expired_line_ids = {c["line_id"] for c in body2["expired_contracts"]}
        assert expired_line_ids == {"L1003", "L1009"}
        assert client.get("/health").json()["reference_date"] == "2026-09-01"

        client.post(f"/sessions/{sid}/messages", json={"message": "hello again"})
        assert "Current system date: 2026-09-01" in captured_system_prompts[-1]

        # 4. Switch to live system clock ('today')
        c3 = client.post("/admin/clock", json={"reference_date": "today"})
        assert c3.status_code == 200
        assert c3.json()["reference_date"] == date.today().isoformat()
        assert c3.json()["clock_mode"] == "system"

        # 5. Invalid date rejected cleanly
        bad = client.post("/admin/clock", json={"reference_date": "not-a-date"})
        assert bad.status_code == 400

        # 6. Reset demo restores corpus baseline 2025-02-25
        rst = client.post("/admin/reset").json()
        assert rst["reference_date"] == "2025-02-25"
        assert rst["clock_mode"] == "fixed"
        assert client.get("/health").json()["reference_date"] == "2025-02-25"
