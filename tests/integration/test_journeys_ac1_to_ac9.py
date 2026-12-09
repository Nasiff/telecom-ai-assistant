"""Full-stack integration tests covering AC-1 through AC-9 over FastAPI + SQLite + BM25 + Gateway."""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient

from src.agent.llm import LLMResponse, ScriptedLLMClient, TokenUsage, ToolCall
from src.agent.tools import TRANSFER_NOTICE
from src.api.main import create_app
from src.config import Settings
from src.db.repositories import BillRepository, Database, GatewayLedgerRepository, LineRepository

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


def _tool_call(name: str, args: dict | str, call_id: str = "call_1") -> LLMResponse:
    raw = args if isinstance(args, str) else json.dumps(args)
    return LLMResponse(
        content=None,
        tool_calls=[ToolCall(id=call_id, name=name, arguments_raw=raw)],
        usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
    )


def _reply(text: str) -> LLMResponse:
    return LLMResponse(
        content=text,
        tool_calls=[],
        usage=TokenUsage(prompt_tokens=120, completion_tokens=40, total_tokens=160),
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


def test_ac1_account_inquiry_verification_and_composite_details(tmp_path: Path) -> None:
    db_path = tmp_path / "ac1.db"
    llm = ScriptedLLMClient(
        [
            # Turn 1: Name-only lookup rejected -> prompts for DOB/ID/phone
            _tool_call("lookup_customer", {"full_name": "Sarah Johnson"}, "c1"),
            _reply("For verification, please provide your date of birth, customer ID, or phone number."),
            # Turn 2: Name + DOB lookup succeeds -> fetches account summary
            _tool_call(
                "lookup_customer",
                {"full_name": "Sarah Johnson", "date_of_birth": "1990-11-22"},
                "c2",
            ),
            _tool_call("get_account_summary", {}, "c3"),
            _reply(
                "Hi Sarah (C1002)! You have 5 lines on Unlimited Plus (999 GB limit), "
                "L1004 has used 15.3 GB, payment methods ****1234 and ****5678, and bill B1005 "
                "is Overdue for $425.00."
            ),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        health = client.get("/health").json()
        assert health["db_ok"] is True
        assert health["reference_date"] == "2025-02-25"
        assert health["retrieval_chunk_count"] > 20

        sid = client.post("/sessions").json()["session_id"]

        r1 = client.post(f"/sessions/{sid}/messages", json={"message": "I'm Sarah Johnson, check my plan"}).json()
        assert r1["tool_trace"][0]["ok"] is False
        assert r1["tool_trace"][0]["error_code"] == "POLICY_VIOLATION"
        assert "date of birth" in r1["reply"].lower()

        r2 = client.post(
            f"/sessions/{sid}/messages",
            json={"message": "My DOB is 1990-11-22. Show my lines, data usage, and bills."},
        ).json()
        assert r2["tool_trace"][0]["ok"] is True
        assert r2["tool_trace"][1]["tool_name"] == "get_account_summary"
        summary = r2["tool_trace"][1]["result_summary"]
        assert summary["line_count"] == 5
        assert summary["customer"]["payment_methods"][0]["masked_account"] == "****1234"

        sess = client.get(f"/sessions/{sid}").json()
        assert sess["customer_id"] == "C1002"
        assert len(sess["messages"]) >= 4


def test_ac2_troubleshooting_verified_citations_retry_strip_and_out_of_corpus(tmp_path: Path) -> None:
    db_path = tmp_path / "ac2.db"
    llm = ScriptedLLMClient(
        [
            # Turn 1: "photos won't text" -> retrieves MMS chunks -> cites [S1] -> expands canonically
            _tool_call("search_support_docs", {"query": "photos won't text MMS APN MMSC"}, "c1"),
            _reply("Please check your MMS APN and MMSC settings and ensure cellular data is active [S1]."),
            # Turn 2: Hallucinated citation [S9] triggers automatic correction turn -> corrected to [S1]
            _tool_call("search_support_docs", {"query": "internet dead with bars mobile data Data Saver"}, "c2"),
            _reply("Check Data Saver mode and mobile data toggle [S9]."),  # invalid ID!
            _reply("Check Data Saver mode and mobile data toggle [S1]."),  # corrected!
            # Turn 3: Still invalid after correction -> fallback strips [S99] cleanly
            _tool_call("search_support_docs", {"query": "VPN connection issues slow mobile data"}, "c3"),
            _reply("Disconnect your VPN if speed is poor [S1] [S99]."),
            _reply("Still citing bad tag [S1] [S99]."),
            # Turn 4: Out-of-corpus query -> no_relevant_results=True -> declines to hallucinate
            _tool_call("search_support_docs", {"query": "How do I bake sourdough bread?"}, "c4"),
            _reply("I'm sorry, baking sourdough bread is not covered in our telecom support documentation."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        sid = client.post("/sessions").json()["session_id"]

        # 1. Valid canonical expansion
        t1 = client.post(f"/sessions/{sid}/messages", json={"message": "My photos won't text"}).json()
        assert "[tech_support_manual.md § " in t1["reply"]
        assert "[S1]" not in t1["reply"]
        assert len(t1["citations"]) == 1
        assert "mms" in t1["citations"][0]["section_path"].lower()

        # 2. Automatic correction turn fixes invalid [S9]
        t2 = client.post(f"/sessions/{sid}/messages", json={"message": "Internet dead with bars"}).json()
        assert "[S9]" not in t2["reply"]
        assert "[tech_support_manual.md § " in t2["reply"]
        assert len(t2["citations"]) == 1

        # 3. Persistent invalid citation stripped safely
        t3 = client.post(f"/sessions/{sid}/messages", json={"message": "My VPN is slowing data"}).json()
        assert "[S99]" not in t3["reply"]
        assert "[tech_support_manual.md § " in t3["reply"]
        assert len(t3["citations"]) == 1

        # 4. Out-of-corpus query
        t4 = client.post(f"/sessions/{sid}/messages", json={"message": "How do I bake sourdough bread?"}).json()
        assert t4["tool_trace"][0]["result_summary"]["no_relevant_results"] is True
        assert t4["citations"] == []
        assert "not covered" in t4["reply"].lower()


def test_ac3_and_ac4_overdue_payment_c1002_b1005_turn_lock_and_guardrails(tmp_path: Path) -> None:
    db_path = tmp_path / "ac34.db"
    llm = ScriptedLLMClient(
        [
            # Turn 1: Verify C1002, try paying Paid bill B1004 (POLICY_VIOLATION),
            # then initiate B1005, then try same-turn confirm (CONFIRMATION_REQUIRED)
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c1"),
            _tool_call("send_payment_request", {"bill_id": "B1004"}, "c2"),
            _tool_call("send_payment_request", {"bill_id": "B1005"}, "c3"),
            _tool_call("confirm_and_make_payment", {"bill_id": "B1005"}, "c4"),
            _reply("Payment request sent for B1005 ($425.00, due 2025-02-26). Please reply to confirm."),
            # Turn 2: Next-turn confirmation succeeds and verifies paid
            _tool_call("confirm_and_make_payment", {"bill_id": "B1005"}, "c5"),
            _reply("Your payment of $425.00 for bill B1005 is complete and verified as Paid."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        sid = client.post("/sessions").json()["session_id"]

        t1 = client.post(
            f"/sessions/{sid}/messages", json={"message": "I'm C1002, pay my overdue bill B1005 now"}
        ).json()
        trace1 = {t["tool_name"] + f"#{i}": t for i, t in enumerate(t1["tool_trace"])}
        assert trace1["send_payment_request#1"]["ok"] is False
        assert trace1["send_payment_request#1"]["error_code"] == "POLICY_VIOLATION"
        assert trace1["send_payment_request#2"]["ok"] is True
        assert trace1["confirm_and_make_payment#3"]["ok"] is False
        assert trace1["confirm_and_make_payment#3"]["error_code"] == "CONFIRMATION_REQUIRED"
        assert t1["workflow_state"]["state"] == "AWAITING_CONFIRMATION"

        t2 = client.post(f"/sessions/{sid}/messages", json={"message": "Yes, confirm payment"}).json()
        assert t2["tool_trace"][0]["ok"] is True
        assert t2["tool_trace"][0]["result_summary"]["bill_status"] == "Paid"
        assert t2["tool_trace"][0]["result_summary"]["verified_paid"] is True
        assert t2["workflow_state"]["state"] == "COMPLETED"

    db = Database(db_path)
    assert BillRepository(db).get_by_id("B1005").status == "Paid"
    assert GatewayLedgerRepository(db).count_entries("B1005") == 1


def test_ac5_cross_session_resume_after_simulated_app_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "ac5.db"

    # Process 1: C1002 starts payment on B1005 and drops off
    llm_run1 = ScriptedLLMClient(
        [
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c1"),
            _tool_call("send_payment_request", {"bill_id": "B1005"}, "c2"),
            _reply("I've sent a payment request for B1005 ($425.00, due 2025-02-26). Please confirm."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm_run1)) as client1:
        sid1 = client1.post("/sessions").json()["session_id"]
        r1 = client1.post(f"/sessions/{sid1}/messages", json={"message": "I'm C1002, pay B1005"}).json()
        assert r1["workflow_state"]["state"] == "AWAITING_CONFIRMATION"

    # Process 2 (simulated full restart): C1002 starts a brand new session
    hydration_seen = False

    def _check_hydration_and_offer(messages: list[dict], tools: list[dict]) -> LLMResponse:
        nonlocal hydration_seen
        for m in messages:
            if m.get("role") == "system" and "ACTIVE PERSISTED WORKFLOW CONTEXT" in str(m.get("content")):
                if "B1005" in str(m.get("content")) and "AWAITING_CONFIRMATION" in str(m.get("content")):
                    hydration_seen = True
        return _reply(
            "Welcome back Sarah! You already have a pending payment request for bill B1005 ($425.00). "
            "Would you like to confirm and complete it or cancel it?"
        )

    llm_run2 = ScriptedLLMClient(
        [
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c3"),
            _check_hydration_and_offer,
            _tool_call("confirm_and_make_payment", {"bill_id": "B1005"}, "c4"),
            _reply("Done! Bill B1005 ($425.00) is now Paid."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm_run2)) as client2:
        sid2 = client2.post("/sessions").json()["session_id"]
        t1 = client2.post(f"/sessions/{sid2}/messages", json={"message": "Hi, I'm C1002"}).json()
        assert hydration_seen is True
        assert "pending payment request" in t1["reply"].lower()
        assert all(t["tool_name"] != "send_payment_request" for t in t1["tool_trace"])

        t2 = client2.post(f"/sessions/{sid2}/messages", json={"message": "Yes, go ahead and pay it"}).json()
        assert t2["tool_trace"][0]["ok"] is True
        assert t2["tool_trace"][0]["result_summary"]["bill_status"] == "Paid"
        assert t2["workflow_state"]["state"] == "COMPLETED"


def test_ac6_transient_503_and_timeout_after_commit_across_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "ac6.db"

    # Part A: TIMEOUT_AFTER_COMMIT via /admin/faults on Process 1
    llm_run1 = ScriptedLLMClient(
        [
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c1"),
            _tool_call("send_payment_request", {"bill_id": "B1005"}, "c2"),
            _reply("Please confirm payment of $425.00 for B1005."),
            _tool_call("confirm_and_make_payment", {"bill_id": "B1005"}, "c3"),
            _reply("The payment gateway timed out, but your request is safely saved. Please retry shortly."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm_run1)) as client1:
        sid1 = client1.post("/sessions").json()["session_id"]
        client1.post(f"/sessions/{sid1}/messages", json={"message": "C1002 pay B1005"})
        fault_resp = client1.post("/admin/faults", json={"fault_mode": "TIMEOUT_AFTER_COMMIT"}).json()
        assert fault_resp["fault_mode"] == "TIMEOUT_AFTER_COMMIT"

        r_fail = client1.post(f"/sessions/{sid1}/messages", json={"message": "Confirm"}).json()
        assert r_fail["tool_trace"][0]["ok"] is False
        assert r_fail["tool_trace"][0]["error_code"] == "SERVICE_UNAVAILABLE"
        assert r_fail["workflow_state"]["state"] == "FAILED_RETRYABLE"

    # Verify split-brain persisted on disk before restart
    db = Database(db_path)
    assert GatewayLedgerRepository(db).count_entries("B1005") == 1
    assert BillRepository(db).get_by_id("B1005").status == "Awaiting Payment"

    # Part B: Simulated restart with healthy gateway reconciles with 1 ledger row
    llm_run2 = ScriptedLLMClient(
        [
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c4"),
            _tool_call("confirm_and_make_payment", {"bill_id": "B1005"}, "c5"),
            _reply("Reconciled! Your bill B1005 is Paid with zero duplicate charges."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm_run2)) as client2:
        sid2 = client2.post("/sessions").json()["session_id"]
        r_ok = client2.post(
            f"/sessions/{sid2}/messages", json={"message": "C1002 retry my payment for B1005"}
        ).json()
        assert r_ok["tool_trace"][1]["ok"] is True
        assert r_ok["tool_trace"][1]["result_summary"]["replayed_idempotent_receipt"] is True
        assert r_ok["tool_trace"][1]["result_summary"]["bill_status"] == "Paid"

    assert GatewayLedgerRepository(db).count_entries("B1005") == 1
    assert BillRepository(db).get_by_id("B1005").status == "Paid"


def test_ac7_hard_outage_degrades_gracefully_and_recovers(tmp_path: Path) -> None:
    db_path = tmp_path / "ac7.db"
    llm = ScriptedLLMClient(
        [
            # Turn 1: Initiate B1005
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c1"),
            _tool_call("send_payment_request", {"bill_id": "B1005"}, "c2"),
            _reply("Confirm $425.00 for B1005?"),
            # Turn 2: Confirm during HARD_OUTAGE -> trips circuit OPEN
            _tool_call("confirm_and_make_payment", {"bill_id": "B1005"}, "c3"),
            _reply("Payment service is down right now; your pending payment request is saved."),
            # Turn 3: Read-only account & RAG continue working during outage
            _tool_call("get_account_summary", {}, "c4"),
            _tool_call("search_support_docs", {"query": "Data Saver mode slow data"}, "c5"),
            _reply("Your account is active and you can turn off Data Saver mode [S1]."),
            # Turn 4: After cooldown & clearing outage, payment completes cleanly
            _tool_call("confirm_and_make_payment", {"bill_id": "B1005"}, "c6"),
            _reply("Payment succeeded! B1005 is Paid."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        sid = client.post("/sessions").json()["session_id"]
        client.post(f"/sessions/{sid}/messages", json={"message": "C1002 pay B1005"})

        client.post("/admin/faults", json={"fault_mode": "HARD_OUTAGE"})
        r_outage = client.post(f"/sessions/{sid}/messages", json={"message": "Confirm"}).json()
        assert r_outage["tool_trace"][0]["error_code"] == "SERVICE_UNAVAILABLE"
        assert r_outage["workflow_state"]["state"] == "FAILED_RETRYABLE"
        assert client.get("/health").json()["circuit_state"] == "OPEN"

        # Read-only + RAG work normally while circuit is OPEN
        r_ro = client.post(f"/sessions/{sid}/messages", json={"message": "Check my plan & data saver"}).json()
        assert r_ro["tool_trace"][0]["ok"] is True
        assert r_ro["tool_trace"][1]["ok"] is True
        assert len(r_ro["citations"]) == 1

        # Wait cooldown, clear outage, complete payment
        time.sleep(0.06)
        client.post("/admin/faults", json={"fault_mode": "NONE"})
        r_rec = client.post(f"/sessions/{sid}/messages", json={"message": "Retry payment now"}).json()
        assert r_rec["tool_trace"][0]["ok"] is True
        assert r_rec["tool_trace"][0]["result_summary"]["bill_status"] == "Paid"
        assert client.get("/health").json()["circuit_state"] == "CLOSED"


def test_ac8_line_suspension_and_expired_contract_escalation(tmp_path: Path) -> None:
    db_path = tmp_path / "ac8.db"

    # Case 1: Valid contract (C1001 / L1003, contract_end_date 2026-06-30 >= 2025-02-25) resumes
    llm_ok = ScriptedLLMClient(
        [
            _tool_call("lookup_customer", {"customer_id": "C1001"}, "c1"),
            _tool_call("resume_line", {"line_id": "L1003"}, "c2"),
            _reply("Line L1003 is now Active. Please reboot your device to restore service."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm_ok)) as client:
        sid = client.post("/sessions").json()["session_id"]
        r = client.post(f"/sessions/{sid}/messages", json={"message": "C1001 resume L1003"}).json()
        assert r["tool_trace"][1]["ok"] is True
        assert r["tool_trace"][1]["result_summary"]["action_required"] == "REBOOT_DEVICE"
        assert "reboot" in r["reply"].lower()

    # Case 2: Expired contract (REFERENCE_DATE = 2026-09-01 > L1009 contract_end_date 2026-08-15)
    llm_exp = ScriptedLLMClient(
        [
            _tool_call("lookup_customer", {"customer_id": "C1003"}, "c3"),
            _tool_call("resume_line", {"line_id": "L1009"}, "c4"),
            _tool_call(
                "transfer_to_human_agents",
                {"reason": "Expired contract on L1009", "summary_context": "C1003 L1009 expired 2026-08-15"},
                "c5",
            ),
            _reply("Your contract expired on 2026-08-15 so I'm transferring you now."),
        ]
    )
    with TestClient(
        create_app(_settings(db_path, REFERENCE_DATE=date(2026, 9, 1)), llm_client=llm_exp)
    ) as client_exp:
        sid = client_exp.post("/sessions").json()["session_id"]
        r = client_exp.post(f"/sessions/{sid}/messages", json={"message": "C1003 resume L1009"}).json()
        assert r["tool_trace"][1]["ok"] is False
        assert r["tool_trace"][1]["error_code"] == "POLICY_VIOLATION"
        assert r["tool_trace"][2]["tool_name"] == "transfer_to_human_agents"
        # Orchestrator guarantees exact transfer notice is present
        assert TRANSFER_NOTICE in r["reply"]


def test_ac9_unified_account_aware_troubleshooting_to_payment_and_resume(tmp_path: Path) -> None:
    db_path = tmp_path / "ac9.db"

    llm = ScriptedLLMClient(
        [
            # Turn 1: Identify C1002, inspect lines + bills + search manual -> initiate payment for B1005
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c1"),
            _tool_call("get_line_details", {}, "c2"),
            _tool_call("get_customer_bills", {}, "c3"),
            _tool_call("search_support_docs", {"query": "mobile data not working line suspended overdue bill"}, "c4"),
            _tool_call("send_payment_request", {"bill_id": "B1005"}, "c5"),
            _reply(
                "Your line L1004 is currently Suspended due to overdue bill B1005 ($425.00, due 2025-02-26) [S1]. "
                "I've sent a payment request—please reply to confirm so we can pay it and resume your line."
            ),
            # Turn 2: Confirm payment -> resume line L1004 -> instruct device reboot
            _tool_call("confirm_and_make_payment", {"bill_id": "B1005"}, "c6"),
            _tool_call("resume_line", {"line_id": "L1004"}, "c7"),
            _reply(
                "Bill B1005 ($425.00) is Paid and line L1004 is Active again. "
                "Please reboot your device now to restore mobile data and cellular service."
            ),
        ]
    )

    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        # Suspend C1002's L1004 so the unified account-aware troubleshooting scenario triggers end-to-end
        db = Database(db_path)
        LineRepository(db).set_status("L1004", "Suspended")

        sid = client.post("/sessions").json()["session_id"]
        t1 = client.post(
            f"/sessions/{sid}/messages",
            json={"message": "Hi I'm C1002, my mobile data isn't working at all!"},
        ).json()
        tool_names_1 = [t["tool_name"] for t in t1["tool_trace"]]
        assert tool_names_1 == [
            "lookup_customer",
            "get_line_details",
            "get_customer_bills",
            "search_support_docs",
            "send_payment_request",
        ]
        assert len(t1["citations"]) >= 1
        assert t1["workflow_state"]["state"] == "AWAITING_CONFIRMATION"

        t2 = client.post(
            f"/sessions/{sid}/messages",
            json={"message": "Yes, please pay B1005 and reactivate my line."},
        ).json()
        assert t2["tool_trace"][0]["tool_name"] == "confirm_and_make_payment"
        assert t2["tool_trace"][0]["ok"] is True
        assert t2["tool_trace"][1]["tool_name"] == "resume_line"
        assert t2["tool_trace"][1]["ok"] is True
        assert "reboot" in t2["reply"].lower()
        assert LineRepository(db).get_by_id("L1004").status == "Active"
        assert BillRepository(db).get_by_id("B1005").status == "Paid"


def test_malformed_tool_json_self_corrects_and_max_steps_fallback(tmp_path: Path) -> None:
    db_path = tmp_path / "edge.db"
    llm = ScriptedLLMClient(
        [
            # Turn 1: Malformed JSON argument -> returns INVALID_ARGUMENTS -> model recovers
            _tool_call("lookup_customer", "{not-valid-json", "c1"),
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c2"),
            _reply("Verified C1002 after fixing JSON!"),
            # Turn 2: 3 consecutive tool calls hit max_steps=3 -> clean fallback
            _tool_call("get_account_summary", {}, "c3"),
            _tool_call("get_customer_bills", {}, "c4"),
            _tool_call("get_line_details", {}, "c5"),
        ]
    )
    with TestClient(create_app(_settings(db_path, MAX_AGENT_STEPS=3), llm_client=llm)) as client:
        sid = client.post("/sessions").json()["session_id"]
        t1 = client.post(f"/sessions/{sid}/messages", json={"message": "I am C1002"}).json()
        assert t1["tool_trace"][0]["error_code"] == "INVALID_ARGUMENTS"
        assert t1["tool_trace"][1]["ok"] is True
        assert "Verified C1002" in t1["reply"]

        t2 = client.post(f"/sessions/{sid}/messages", json={"message": "Loop forever"}).json()
        assert "step limit" in t2["reply"].lower()


def test_list_plans_public_and_c1004_zero_line_account(tmp_path: Path) -> None:
    db_path = tmp_path / "plans.db"
    llm = ScriptedLLMClient(
        [
            _tool_call("list_plans", {}, "c1"),
            _reply("We offer 5 plans including IoT Basic ($15), Basic Plan ($40), and Unlimited Plus ($85)."),
            _tool_call("lookup_customer", {"customer_id": "C1004"}, "c2"),
            _tool_call("get_account_summary", {}, "c3"),
            _reply("Hi Emma (C1004), your account is Pending Verification with 0 active lines."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        sid = client.post("/sessions").json()["session_id"]

        r1 = client.post(f"/sessions/{sid}/messages", json={"message": "What plans do you offer?"}).json()
        assert r1["tool_trace"][0]["tool_name"] == "list_plans"
        assert r1["tool_trace"][0]["ok"] is True
        assert len(r1["tool_trace"][0]["result_summary"]["plans"]) == 5

        r2 = client.post(f"/sessions/{sid}/messages", json={"message": "I'm C1004, check my account"}).json()
        assert r2["tool_trace"][1]["result_summary"]["line_count"] == 0
        assert r2["tool_trace"][1]["result_summary"]["customer"]["account_status"] == "Pending Verification"


def test_session_blocks_mid_session_customer_switch(tmp_path: Path) -> None:
    db_path = tmp_path / "switch.db"
    llm = ScriptedLLMClient(
        [
            _tool_call("lookup_customer", {"customer_id": "C1001"}, "c1"),
            _reply("Verified John Smith (C1001)."),
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c2"),
            _reply("For privacy, please start a new session to access a different customer account."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        sid = client.post("/sessions").json()["session_id"]
        r1 = client.post(f"/sessions/{sid}/messages", json={"message": "Hi I'm C1001"}).json()
        assert r1["tool_trace"][0]["ok"] is True

        r2 = client.post(f"/sessions/{sid}/messages", json={"message": "Now show me C1002's bills"}).json()
        assert r2["tool_trace"][0]["ok"] is False
        assert r2["tool_trace"][0]["error_code"] == "POLICY_VIOLATION"

        sess = client.get(f"/sessions/{sid}").json()
        assert sess["customer_id"] == "C1001"


def test_llm_outage_degrades_gracefully_without_500_and_preserves_workflow(tmp_path: Path) -> None:
    db_path = tmp_path / "llm_down.db"

    def _raise_outage(messages: list[dict], tools: list[dict]) -> LLMResponse:
        raise RuntimeError("Upstream LLM 503 Service Unavailable")

    llm = ScriptedLLMClient(
        [
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c1"),
            _tool_call("send_payment_request", {"bill_id": "B1005"}, "c2"),
            _reply("Payment request created for B1005 ($425.00). Please confirm."),
            _raise_outage,
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        sid = client.post("/sessions").json()["session_id"]
        r1 = client.post(f"/sessions/{sid}/messages", json={"message": "C1002 pay B1005"})
        assert r1.status_code == 200
        assert r1.json()["degraded"] is False

        r2 = client.post(f"/sessions/{sid}/messages", json={"message": "Yes, confirm"})
        assert r2.status_code == 200
        body = r2.json()
        assert body["degraded"] is True
        assert "temporarily unavailable" in body["reply"].lower()
        assert body["workflow_state"]["state"] == "AWAITING_CONFIRMATION"
        assert body["workflow_state"]["payload"]["bill_id"] == "B1005"

        # Verify assistant fallback reply was persisted (no orphaned user message)
        sess = client.get(f"/sessions/{sid}").json()
        assert sess["messages"][-1]["role"] == "assistant"


def test_incomplete_requests_and_single_leading_system_message_invariant(tmp_path: Path) -> None:
    db_path = tmp_path / "portable.db"
    observed_system_indices: list[list[int]] = []

    def _record_and_respond(reply: LLMResponse):
        def _fn(messages: list[dict], tools: list[dict]) -> LLMResponse:
            observed_system_indices.append(
                [idx for idx, m in enumerate(messages) if m.get("role") == "system"]
            )
            return reply

        return _fn

    llm = ScriptedLLMClient(
        [
            # Turn 1: Ambiguous/incomplete request -> clarifies before any tool call
            _record_and_respond(
                _reply("I'd be happy to help pay your bill! Please share your customer ID, phone number, or full name and date of birth.")
            ),
            # Turn 2: Verify C1002 -> search docs -> bad citation [S9] -> correction pass -> valid [S1]
            _record_and_respond(_tool_call("lookup_customer", {"customer_id": "C1002"}, "c1")),
            _record_and_respond(_tool_call("send_payment_request", {"bill_id": "B1005"}, "c2")),
            _record_and_respond(_tool_call("search_support_docs", {"query": "Data Saver Mode"}, "c3")),
            _record_and_respond(_reply("Check Data Saver mode [S9].")),
            _record_and_respond(_reply("Check Data Saver mode [S1].")),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        sid = client.post("/sessions").json()["session_id"]
        t1 = client.post(f"/sessions/{sid}/messages", json={"message": "Pay my bill"}).json()
        assert t1["tool_trace"] == []
        assert "customer id" in t1["reply"].lower()

        t2 = client.post(
            f"/sessions/{sid}/messages",
            json={"message": "I'm C1002, start paying B1005 and explain Data Saver mode"},
        ).json()
        assert len(t2["citations"]) == 1
        assert "[S9]" not in t2["reply"]
        # Every LLM call must have strictly one system message at index 0 (provider portability)
        assert observed_system_indices
        assert all(indices == [0] for indices in observed_system_indices)


def test_api_404_and_422_validation_errors(tmp_path: Path) -> None:
    db_path = tmp_path / "http_err.db"
    with TestClient(create_app(_settings(db_path), llm_client=ScriptedLLMClient())) as client:
        assert client.get("/sessions/sess_does_not_exist").status_code == 404
        assert (
            client.post("/sessions/sess_does_not_exist/messages", json={"message": "Hi"}).status_code
            == 404
        )
        sid = client.post("/sessions").json()["session_id"]
        assert client.post(f"/sessions/{sid}/messages", json={"message": ""}).status_code == 422
        assert (
            client.post("/admin/faults", json={"fault_mode": "INVALID_MODE"}).status_code == 422
        )


def test_list_sessions_and_same_session_resume_after_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "resume_same.db"

    # Process 1: C1002 starts a session and initiates B1005 payment, then leaves
    llm1 = ScriptedLLMClient(
        [
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c1"),
            _tool_call("send_payment_request", {"bill_id": "B1005"}, "c2"),
            _reply("Payment request sent for B1005 ($425.00). Please confirm in your next message."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm1)) as client1:
        sid = client1.post("/sessions").json()["session_id"]
        client1.post(f"/sessions/{sid}/messages", json={"message": "Hi I'm C1002, pay B1005"})

    # Process 2 (simulated restart): discover via GET /sessions and resume the exact same session_id
    observed_history_counts: list[int] = []

    def _confirm_and_check_history(messages: list[dict], tools: list[dict]) -> LLMResponse:
        observed_history_counts.append(
            sum(1 for m in messages if m.get("role") in ("user", "assistant"))
        )
        return _tool_call("confirm_and_make_payment", {"bill_id": "B1005"}, "c3")

    llm2 = ScriptedLLMClient(
        [
            _confirm_and_check_history,
            _reply("Completed payment for B1005 ($425.00) on your resumed session."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm2)) as client2:
        listed = client2.get("/sessions").json()["sessions"]
        assert len(listed) == 1
        assert listed[0]["session_id"] == sid
        assert listed[0]["customer_id"] == "C1002"
        assert listed[0]["message_count"] == 2
        assert listed[0]["active_workflow_state"] == "AWAITING_CONFIRMATION"
        assert listed[0]["active_workflow_bill_id"] == "B1005"
        assert "pay B1005" in (listed[0]["last_user_message"] or "")

        filtered_c1001 = client2.get("/sessions", params={"customer_id": "C1001"}).json()["sessions"]
        assert filtered_c1001 == []

        # Reattach to the same session_id without re-verifying; history + customer_id are intact
        r_resumed = client2.post(f"/sessions/{sid}/messages", json={"message": "Yes, confirm!"}).json()
        assert observed_history_counts == [3]  # prior user + prior assistant + new user turn
        assert r_resumed["workflow_state"]["state"] == "COMPLETED"
        assert r_resumed["tool_trace"][0]["result_summary"]["bill_status"] == "Paid"


def test_cross_session_unfinished_troubleshooting_context_hydration(tmp_path: Path) -> None:
    db_path = tmp_path / "resume_troubleshoot.db"

    # Session 1: C1002 troubleshoots MMS (NO payment workflow created) and disconnects
    llm1 = ScriptedLLMClient(
        [
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c1"),
            _tool_call("search_support_docs", {"query": "photos won't text MMS APN MMSC"}, "c2"),
            _reply("Let's check your APN MMSC URL settings [S1]. Have you checked your APN settings yet?"),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm1)) as client1:
        sid1 = client1.post("/sessions").json()["session_id"]
        r1 = client1.post(
            f"/sessions/{sid1}/messages",
            json={"message": "Hi I'm C1002, my photos won't text to my friends"},
        ).json()
        assert len(r1["citations"]) >= 1
        assert r1["workflow_state"] is None

    # Session 2 (brand-new session after restart): verifies C1002 -> hydrates prior conversation context
    prior_context_seen = False
    system_indices: list[list[int]] = []

    def _inspect_prior_context(messages: list[dict], tools: list[dict]) -> LLMResponse:
        nonlocal prior_context_seen
        system_indices.append([i for i, m in enumerate(messages) if m.get("role") == "system"])
        sys_text = str(messages[0].get("content", ""))
        if (
            "RECENT PRIOR CONVERSATION CONTEXT" in sys_text
            and sid1 in sys_text
            and "photos won't text" in sys_text
        ):
            prior_context_seen = True
        return _reply("Welcome back Sarah! Earlier we were troubleshooting why your photos won't text—did you check your APN MMSC settings?")

    llm2 = ScriptedLLMClient(
        [
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c3"),
            _inspect_prior_context,
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm2)) as client2:
        sid2 = client2.post("/sessions").json()["session_id"]
        r2 = client2.post(f"/sessions/{sid2}/messages", json={"message": "Hi, I'm back (C1002)"}).json()
        assert prior_context_seen is True
        assert system_indices == [[0]]
        assert "photos won't text" in r2["reply"].lower()


def test_cli_session_list_and_attach_helpers(tmp_path: Path, capsys) -> None:
    import cli as cli_mod

    db_path = tmp_path / "cli_helpers.db"
    llm = ScriptedLLMClient(
        [
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "c1"),
            _reply("Verified Sarah Johnson (C1002)."),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        sid = client.post("/sessions").json()["session_id"]
        client.post(f"/sessions/{sid}/messages", json={"message": "Hi I'm C1002"})

        cli_mod._list_sessions(client)  # type: ignore[arg-type]
        out_list = capsys.readouterr().out
        assert sid in out_list
        assert "C1002" in out_list

        attached = cli_mod._attach_session(client, sid)  # type: ignore[arg-type]
        out_attach = capsys.readouterr().out
        assert attached == sid
        assert "Verified Sarah Johnson" in out_attach

        missing = cli_mod._attach_session(client, "sess_nonexistent")  # type: ignore[arg-type]
        assert missing is None


def test_admin_reset_restores_fresh_demo_state_and_gateway(tmp_path: Path) -> None:
    db_path = tmp_path / "reset_demo.db"
    llm = ScriptedLLMClient(
        [
            # Pay C1002 / B1005 and resume C1001 / L1003, plus trip gateway circuit breaker
            _tool_call("lookup_customer", {"customer_id": "C1002"}, "r1"),
            _tool_call("send_payment_request", {"bill_id": "B1005"}, "r2"),
            _reply("Confirm $425.00 for B1005?"),
            _tool_call("confirm_and_make_payment", {"bill_id": "B1005"}, "r3"),
            _reply("Paid B1005!"),
            _tool_call("lookup_customer", {"customer_id": "C1001"}, "r4"),
            _tool_call("resume_line", {"line_id": "L1003"}, "r5"),
            _reply("Resumed L1003!"),
        ]
    )
    with TestClient(create_app(_settings(db_path), llm_client=llm)) as client:
        sid1 = client.post("/sessions").json()["session_id"]
        client.post(f"/sessions/{sid1}/messages", json={"message": "C1002 pay B1005"})
        client.post(f"/sessions/{sid1}/messages", json={"message": "Confirm"})

        sid2 = client.post("/sessions").json()["session_id"]
        client.post(f"/sessions/{sid2}/messages", json={"message": "C1001 resume L1003"})

        client.post("/admin/faults", json={"fault_mode": "HARD_OUTAGE"})
        assert client.get("/health").json()["fault_mode"] == "HARD_OUTAGE"

        db = Database(db_path)
        assert BillRepository(db).get_by_id("B1005").status == "Paid"
        assert LineRepository(db).get_by_id("L1003").status == "Active"
        assert GatewayLedgerRepository(db).count_entries("B1005") == 1
        assert len(client.get("/sessions").json()["sessions"]) == 2

        # Trigger in-place live demo reset
        reset_resp = client.post("/admin/reset")
        assert reset_resp.status_code == 200
        body = reset_resp.json()
        assert body["status"] == "reset"
        assert body["seeded_counts"] == {
            "plans": 5,
            "devices": 9,
            "customers": 4,
            "lines": 9,
            "bills": 6,
        }
        assert body["fault_mode"] == "NONE"
        assert body["circuit_state"] == "CLOSED"

        # Verify DB tables, ledger, sessions, and gateway all restored cleanly
        assert BillRepository(db).get_by_id("B1005").status == "Overdue"
        assert LineRepository(db).get_by_id("L1003").status == "Suspended"
        assert GatewayLedgerRepository(db).count_entries() == 0
        assert client.get("/sessions").json()["sessions"] == []
        assert client.get("/health").json()["fault_mode"] == "NONE"
        assert client.get("/health").json()["circuit_state"] == "CLOSED"
