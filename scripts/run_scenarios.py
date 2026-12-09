"""Repeatable end-to-end demo exercising all 3 journeys, unified troubleshooting, resume, and outages."""

from __future__ import annotations

import json
import tempfile
import time
from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient

from src.agent.llm import LLMResponse, ScriptedLLMClient, ToolCall
from src.api.main import create_app
from src.config import Settings
from src.db.repositories import BillRepository, Database, GatewayLedgerRepository, LineRepository

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def _tc(name: str, args: dict, call_id: str) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCall(id=call_id, name=name, arguments_raw=json.dumps(args))],
    )


def _msg(text: str) -> LLMResponse:
    return LLMResponse(content=text, tool_calls=[])


def _make_settings(db_path: Path, **overrides: object) -> Settings:
    cfg: dict[str, object] = {
        "LLM_MODE": "mock",
        "REFERENCE_DATE": date(2025, 2, 25),
        "DB_PATH": db_path,
        "DATA_DIR": DATA_DIR,
        "PAYMENT_FAULT_MODE": "NONE",
        "PAYMENT_TRANSIENT_FAILURES": 2,
        "PAYMENT_RETRY_MAX_ATTEMPTS": 3,
        "PAYMENT_RETRY_BASE_DELAY_SECONDS": 0.005,
        "PAYMENT_CIRCUIT_FAILURE_THRESHOLD": 3,
        "PAYMENT_CIRCUIT_COOLDOWN_SECONDS": 0.05,
    }
    cfg.update(overrides)
    return Settings(**cfg)  # type: ignore[arg-type]


def _banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def run_all_scenarios() -> None:
    with tempfile.TemporaryDirectory(prefix="telecom_demo_") as tmp:
        tmp_dir = Path(tmp)

        # ------------------------------------------------------------------
        # Scenario 1: Journey 1 (Account Inquiry + Verification Policy)
        # ------------------------------------------------------------------
        _banner("1. Journey 1 — Account Inquiry & Verification Guardrail")
        llm1 = ScriptedLLMClient(
            [
                _tc("lookup_customer", {"full_name": "Sarah Johnson"}, "s1_1"),
                _msg("To protect your account, please share your date of birth, customer ID, or phone number."),
                _tc("lookup_customer", {"full_name": "Sarah Johnson", "date_of_birth": "1990-11-22"}, "s1_2"),
                _tc("get_account_summary", {}, "s1_3"),
                _msg(
                    "Verified Sarah Johnson (C1002). You have 5 active lines on Unlimited Plus (999 GB limit), "
                    "payment methods ending in 1234 and 5678, and overdue bill B1005 ($425.00, due 2025-02-26)."
                ),
            ]
        )
        with TestClient(create_app(_make_settings(tmp_dir / "s1.db"), llm_client=llm1)) as client:
            sid = client.post("/sessions").json()["session_id"]
            r1 = client.post(f"/sessions/{sid}/messages", json={"message": "Hi, I'm Sarah Johnson. Check my plan."}).json()
            print(f"[Turn 1] Policy block: {r1['tool_trace'][0]['error_code']} -> {r1['reply']}")
            r2 = client.post(f"/sessions/{sid}/messages", json={"message": "My DOB is 1990-11-22."}).json()
            print(f"[Turn 2] Verified reply: {r2['reply']}")
            assert r1["tool_trace"][0]["error_code"] == "POLICY_VIOLATION"
            assert r2["tool_trace"][1]["result_summary"]["line_count"] == 5

        # ------------------------------------------------------------------
        # Scenario 2: Journey 2 (Grounded Troubleshooting + Citations + Out-of-Corpus)
        # ------------------------------------------------------------------
        _banner("2. Journey 2 — Grounded Troubleshooting & Verified Citations")
        llm2 = ScriptedLLMClient(
            [
                _tc("search_support_docs", {"query": "photos won't text MMS APN MMSC mobile data"}, "s2_1"),
                _msg("Please check your APN MMSC URL and ensure mobile data is enabled for MMS [S1]."),
                _tc("search_support_docs", {"query": "How do I bake sourdough bread?"}, "s2_2"),
                _msg("That topic is not covered in our telecom support documentation."),
            ]
        )
        with TestClient(create_app(_make_settings(tmp_dir / "s2.db"), llm_client=llm2)) as client:
            sid = client.post("/sessions").json()["session_id"]
            r1 = client.post(f"/sessions/{sid}/messages", json={"message": "My photos won't text!"}).json()
            print(f"[Turn 1] Cited reply: {r1['reply']}")
            print(f"         Citations: {[c['canonical_ref'] for c in r1['citations']]}")
            r2 = client.post(f"/sessions/{sid}/messages", json={"message": "How do I bake sourdough bread?"}).json()
            print(f"[Turn 2] Out-of-corpus: {r2['reply']} (hits={r2['tool_trace'][0]['result_summary']['chunk_count']})")
            assert len(r1["citations"]) == 1
            assert r2["tool_trace"][0]["result_summary"]["no_relevant_results"] is True

        # ------------------------------------------------------------------
        # Scenario 3: Journey 3 (C1002 / B1005 Payment + Turn Lock + Internal Verify)
        # ------------------------------------------------------------------
        _banner("3. Journey 3 — Overdue Bill Payment (C1002 / B1005) & Same-Turn Lock")
        llm3 = ScriptedLLMClient(
            [
                _tc("lookup_customer", {"customer_id": "C1002"}, "s3_1"),
                _tc("send_payment_request", {"bill_id": "B1005"}, "s3_2"),
                _tc("confirm_and_make_payment", {"bill_id": "B1005"}, "s3_3"),
                _msg("Payment request created for B1005 ($425.00, due 2025-02-26). Please confirm in your next message."),
                _tc("confirm_and_make_payment", {"bill_id": "B1005"}, "s3_4"),
                _msg("Payment of $425.00 for bill B1005 succeeded and has been verified as Paid."),
            ]
        )
        db3 = tmp_dir / "s3.db"
        with TestClient(create_app(_make_settings(db3), llm_client=llm3)) as client:
            sid = client.post("/sessions").json()["session_id"]
            r1 = client.post(f"/sessions/{sid}/messages", json={"message": "I'm C1002, pay B1005 immediately"}).json()
            print(f"[Turn 1] Same-turn confirm blocked: {r1['tool_trace'][2]['error_code']} | wf={r1['workflow_state']['state']}")
            r2 = client.post(f"/sessions/{sid}/messages", json={"message": "Yes, I confirm paying $425.00 for B1005"}).json()
            print(f"[Turn 2] Next-turn confirm: {r2['reply']} | wf={r2['workflow_state']['state']}")
            assert r1["tool_trace"][2]["error_code"] == "CONFIRMATION_REQUIRED"
            assert r2["workflow_state"]["state"] == "COMPLETED"
            assert BillRepository(Database(db3)).get_by_id("B1005").status == "Paid"

        # ------------------------------------------------------------------
        # Scenario 4: Unified Account-Aware Troubleshooting (Suspended Line -> Pay -> Resume -> Reboot)
        # ------------------------------------------------------------------
        _banner("4. Unified Account-Aware Troubleshooting (Suspended Line -> Pay -> Resume -> Reboot)")
        db4 = tmp_dir / "s4.db"
        llm4 = ScriptedLLMClient(
            [
                _tc("lookup_customer", {"customer_id": "C1002"}, "s4_1"),
                _tc("get_line_details", {}, "s4_2"),
                _tc("get_customer_bills", {}, "s4_3"),
                _tc("search_support_docs", {"query": "mobile data not working line suspended overdue bill"}, "s4_4"),
                _tc("send_payment_request", {"bill_id": "B1005"}, "s4_5"),
                _msg("Your line L1004 is Suspended due to overdue bill B1005 ($425.00) [S1]. Please confirm payment to restore service."),
                _tc("confirm_and_make_payment", {"bill_id": "B1005"}, "s4_6"),
                _tc("resume_line", {"line_id": "L1004"}, "s4_7"),
                _msg("Bill B1005 is Paid and line L1004 is now Active. Please reboot your device to restore cellular service."),
            ]
        )
        with TestClient(create_app(_make_settings(db4), llm_client=llm4)) as client:
            LineRepository(Database(db4)).set_status("L1004", "Suspended")
            sid = client.post("/sessions").json()["session_id"]
            r1 = client.post(f"/sessions/{sid}/messages", json={"message": "I'm C1002 and my mobile data stopped working"}).json()
            print(f"[Turn 1] Root cause diagnosed: {r1['reply']}")
            r2 = client.post(f"/sessions/{sid}/messages", json={"message": "Yes, pay B1005 and resume my line"}).json()
            print(f"[Turn 2] Restored: {r2['reply']}")
            assert LineRepository(Database(db4)).get_by_id("L1004").status == "Active"

        # ------------------------------------------------------------------
        # Scenario 5: Cross-Session Resume After Simulated Process Restart
        # ------------------------------------------------------------------
        _banner("5. Cross-Session Resume After Simulated Process Restart")
        db5 = tmp_dir / "s5.db"
        llm5a = ScriptedLLMClient(
            [
                _tc("lookup_customer", {"customer_id": "C1002"}, "s5_1"),
                _tc("send_payment_request", {"bill_id": "B1005"}, "s5_2"),
                _msg("Payment request sent for B1005 ($425.00). Please reply to confirm."),
            ]
        )
        with TestClient(create_app(_make_settings(db5), llm_client=llm5a)) as client_a:
            sid_a = client_a.post("/sessions").json()["session_id"]
            client_a.post(f"/sessions/{sid_a}/messages", json={"message": "I'm C1002, start payment for B1005"})
            print("[Process 1] Started payment for B1005; customer disconnected before confirming.")

        llm5b = ScriptedLLMClient(
            [
                _tc("lookup_customer", {"customer_id": "C1002"}, "s5_3"),
                _msg("Welcome back! You have a pending payment for B1005 ($425.00). Confirm or cancel?"),
                _tc("confirm_and_make_payment", {"bill_id": "B1005"}, "s5_4"),
                _msg("Completed your resumed payment for B1005 ($425.00)."),
            ]
        )
        with TestClient(create_app(_make_settings(db5), llm_client=llm5b)) as client_b:
            sid_b = client_b.post("/sessions").json()["session_id"]
            r1 = client_b.post(f"/sessions/{sid_b}/messages", json={"message": "Hi, I'm back (C1002)"}).json()
            print(f"[Process 2 / New Session] Hydrated reply: {r1['reply']}")
            r2 = client_b.post(f"/sessions/{sid_b}/messages", json={"message": "Confirm payment"}).json()
            print(f"[Process 2 / Confirm] {r2['reply']} | wf={r2['workflow_state']['state']}")
            assert r2["workflow_state"]["state"] == "COMPLETED"

        # ------------------------------------------------------------------
        # Scenario 6: Fault Injection — TIMEOUT_AFTER_COMMIT Split-Brain + HARD_OUTAGE Recovery
        # ------------------------------------------------------------------
        _banner("6. Fault Injection — Split-Brain Reconciliation & Circuit-Breaker Recovery")
        db6 = tmp_dir / "s6.db"
        llm6a = ScriptedLLMClient(
            [
                _tc("lookup_customer", {"customer_id": "C1002"}, "s6_1"),
                _tc("send_payment_request", {"bill_id": "B1005"}, "s6_2"),
                _msg("Please confirm $425.00 for B1005."),
                _tc("confirm_and_make_payment", {"bill_id": "B1005"}, "s6_3"),
                _msg("Payment timed out; your request is preserved safely for retry."),
            ]
        )
        with TestClient(create_app(_make_settings(db6), llm_client=llm6a)) as client_a:
            sid_a = client_a.post("/sessions").json()["session_id"]
            client_a.post(f"/sessions/{sid_a}/messages", json={"message": "C1002 pay B1005"})
            client_a.post("/admin/faults", json={"fault_mode": "TIMEOUT_AFTER_COMMIT"})
            r_to = client_a.post(f"/sessions/{sid_a}/messages", json={"message": "Confirm"}).json()
            ledger_count = GatewayLedgerRepository(Database(db6)).count_entries("B1005")
            local_status = BillRepository(Database(db6)).get_by_id("B1005").status
            print(
                f"[TIMEOUT_AFTER_COMMIT] wf={r_to['workflow_state']['state']} | "
                f"external_ledger_rows={ledger_count} | local_bill_status={local_status}"
            )
            assert ledger_count == 1 and local_status == "Awaiting Payment"

        # Restart into HARD_OUTAGE first to verify graceful degradation, then recover & reconcile
        llm6b = ScriptedLLMClient(
            [
                _tc("lookup_customer", {"customer_id": "C1002"}, "s6_4"),
                _tc("confirm_and_make_payment", {"bill_id": "B1005"}, "s6_5"),
                _msg("Payment gateway is experiencing a hard outage; read-only help remains available."),
                _tc("get_account_summary", {}, "s6_6"),
                _msg("Read-only account lookup succeeded during payment outage."),
                _tc("confirm_and_make_payment", {"bill_id": "B1005"}, "s6_7"),
                _msg("Reconciled original receipt with zero double charge; B1005 is now Paid."),
            ]
        )
        with TestClient(create_app(_make_settings(db6), llm_client=llm6b)) as client_b:
            sid_b = client_b.post("/sessions").json()["session_id"]
            client_b.post("/admin/faults", json={"fault_mode": "HARD_OUTAGE"})
            r_out = client_b.post(f"/sessions/{sid_b}/messages", json={"message": "C1002 retry payment"}).json()
            print(f"[HARD_OUTAGE] circuit={client_b.get('/health').json()['circuit_state']} | wf={r_out['workflow_state']['state']}")
            r_ro = client_b.post(f"/sessions/{sid_b}/messages", json={"message": "Show my account summary"}).json()
            print(f"[Graceful Degradation] Read-only ok={r_ro['tool_trace'][0]['ok']}")

            time.sleep(0.06)
            client_b.post("/admin/faults", json={"fault_mode": "NONE"})
            r_rec = client_b.post(f"/sessions/{sid_b}/messages", json={"message": "Retry now"}).json()
            summary = r_rec["tool_trace"][0]["result_summary"]
            final_ledger = GatewayLedgerRepository(Database(db6)).count_entries("B1005")
            print(
                f"[Reconciled After Restart] replayed={summary['replayed_idempotent_receipt']} | "
                f"bill_status={summary['bill_status']} | external_ledger_rows={final_ledger}"
            )
            assert summary["replayed_idempotent_receipt"] is True
            assert final_ledger == 1

    print("\nAll 6 end-to-end demo scenarios passed cleanly!")


if __name__ == "__main__":
    run_all_scenarios()
