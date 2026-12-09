"""Interactive CLI client for the Telecom AI Support Assistant REST API with session resume."""

from __future__ import annotations

import argparse
import os
import sys

import httpx


def _print_help() -> None:
    print(
        "Commands:\n"
        "  /sessions [customer_id]  List recent persisted sessions\n"
        "  /resume <session_id>     Reattach to an existing session and replay history\n"
        "  /history                 Show messages and active workflows for the current session\n"
        "  /new                     Start a fresh session (for testing cross-session resume)\n"
        "  /reset                   Wipe DB/sessions/ledger, re-seed from data/db.toml & reset faults\n"
        "  /help                    Show this command list\n"
        "  quit / exit              Leave the CLI (your session stays persisted)\n"
    )


def _render_session_replay(detail: dict, *, max_messages: int = 8) -> None:
    customer = detail.get("customer_id") or "unverified"
    print(f"[Session {detail['session_id']} | Customer: {customer} | Status: {detail['status']}]")
    for wf in detail.get("active_workflows", []):
        payload = wf.get("payload", {})
        bill = payload.get("bill_id", "unknown")
        amt = payload.get("amount_due", "unknown")
        print(f"  Active Workflow: {wf['workflow_type']} [{wf['state']}] — Bill {bill} (${amt})")

    chat_msgs = [m for m in detail.get("messages", []) if m.get("role") in ("user", "assistant")]
    if chat_msgs:
        omitted = max(0, len(chat_msgs) - max_messages)
        if omitted:
            print(f"  ... ({omitted} earlier message(s) omitted) ...")
        for msg in chat_msgs[-max_messages:]:
            speaker = "You" if msg["role"] == "user" else "Assistant"
            print(f"  {speaker}> {msg['content']}")
    else:
        print("  (No messages yet in this session.)")
    print()


def _attach_session(client: httpx.Client, session_id: str) -> str | None:
    resp = client.get(f"/sessions/{session_id}")
    if resp.status_code == 404:
        print(f"[Session '{session_id}' not found. Run /sessions to list available sessions.]\n", file=sys.stderr)
        return None
    resp.raise_for_status()
    _render_session_replay(resp.json())
    return session_id


def _list_sessions(client: httpx.Client, customer_id: str | None = None) -> None:
    params: dict[str, object] = {"limit": 15}
    if customer_id:
        params["customer_id"] = customer_id
    resp = client.get("/sessions", params=params)
    resp.raise_for_status()
    sessions = resp.json().get("sessions", [])
    if not sessions:
        print("[No persisted sessions found.]\n")
        return
    print("Recent Sessions:")
    for s in sessions:
        cid = s.get("customer_id") or "unverified"
        wf = ""
        if s.get("active_workflow_state"):
            bill = s.get("active_workflow_bill_id") or ""
            wf = f" | PENDING {bill} [{s['active_workflow_state']}]"
        preview = (s.get("last_user_message") or "").replace("\n", " ").strip()
        if len(preview) > 50:
            preview = preview[:47] + "..."
        preview_bit = f' | "{preview}"' if preview else ""
        print(f"  - {s['session_id']} | {cid} | msgs={s['message_count']}{wf}{preview_bit}")
    print("Use '/resume <session_id>' to continue any session.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive CLI for Telecom AI Support Assistant")
    parser.add_argument(
        "--session",
        "-s",
        default=None,
        help="Resume an existing session_id instead of creating a new one.",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("API_BASE_URL", "http://127.0.0.1:8000"),
        help="Target FastAPI server base URL.",
    )
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    with httpx.Client(base_url=base_url, timeout=60.0) as client:
        if args.session:
            session_id = _attach_session(client, args.session)
            if session_id is None:
                sys.exit(1)
        else:
            resp = client.post("/sessions")
            resp.raise_for_status()
            session_id = resp.json()["session_id"]
            print(f"Connected to {base_url} | Session: {session_id}")
        print("Type a message, or '/help' for session commands ('/sessions', '/resume <id>', '/new', '/reset', 'quit').\n")

        while True:
            try:
                user_input = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print(f"\nGoodbye! Resume later with: uv run python cli.py --session {session_id}")
                break
            if not user_input:
                continue
            lower = user_input.lower()
            if lower in {"quit", "exit"}:
                print(f"Goodbye! Resume later with: uv run python cli.py --session {session_id}")
                break
            if lower == "/help":
                _print_help()
                continue
            if lower == "/new":
                session_id = client.post("/sessions").json()["session_id"]
                print(f"[Started new session: {session_id}]\n")
                continue
            if lower == "/reset":
                reset_resp = client.post("/admin/reset")
                reset_resp.raise_for_status()
                reset_data = reset_resp.json()
                session_id = client.post("/sessions").json()["session_id"]
                print(
                    f"[Demo reset complete: re-seeded {reset_data['seeded_counts']} | "
                    f"fault={reset_data['fault_mode']} | circuit={reset_data['circuit_state']}]"
                )
                print(f"[Started fresh session: {session_id}]\n")
                continue
            if lower == "/history":
                _attach_session(client, session_id)
                continue
            if lower.startswith("/sessions"):
                parts = user_input.split(maxsplit=1)
                _list_sessions(client, customer_id=parts[1].strip() if len(parts) > 1 else None)
                continue
            if lower.startswith("/resume"):
                parts = user_input.split(maxsplit=1)
                if len(parts) < 2 or not parts[1].strip():
                    print("Usage: /resume <session_id>\n")
                    continue
                resumed = _attach_session(client, parts[1].strip())
                if resumed:
                    session_id = resumed
                continue

            r = client.post(f"/sessions/{session_id}/messages", json={"message": user_input})
            if r.status_code != 200:
                print(f"[Error {r.status_code}]: {r.text}\n", file=sys.stderr)
                continue
            data = r.json()
            print(f"\nAssistant> {data['reply']}")
            if data.get("degraded"):
                print("  [Notice: Degraded mode — AI service temporarily unavailable; session state preserved]")
            for rec in data.get("reconciled_payments", []):
                print(
                    f"  [Auto-Reconciled: Bill {rec['bill_id']} (${rec['amount_paid']}) "
                    f"-> Paid | Receipt: {rec['receipt_id']}]"
                )
            if data.get("escalation_id"):
                print(f"  Escalation Ticket: {data['escalation_id']}")
            if data.get("citations"):
                refs = ", ".join(c["canonical_ref"] for c in data["citations"])
                print(f"  Sources: {refs}")
            if data.get("workflow_state"):
                wf = data["workflow_state"]
                print(f"  Workflow: {wf['workflow_type']} [{wf['state']}]")
            print()


if __name__ == "__main__":
    main()
