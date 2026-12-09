"""Unit tests for the LangGraph StateGraph orchestrator topology, routing, and edge cases."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from src.agent.llm import LLMResponse, ScriptedLLMClient, ToolCall
from src.api.main import build_container
from src.config import Settings

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "data"


def _make_settings(db_path: Path, *, max_agent_steps: int = 10) -> Settings:
    return Settings(
        LLM_MODE="mock",
        REFERENCE_DATE=date(2025, 2, 25),
        DB_PATH=db_path,
        DATA_DIR=DATA_DIR,
        MAX_AGENT_STEPS=max_agent_steps,
        PAYMENT_FAULT_MODE="NONE",
        PAYMENT_RETRY_BASE_DELAY_SECONDS=0.001,
        PAYMENT_CIRCUIT_COOLDOWN_SECONDS=0.05,
    )


def test_compiled_langgraph_topology_and_mermaid_export(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path / "topo.db"), llm_client=ScriptedLLMClient())
    graph = container.orchestrator._graph.get_graph()

    expected_nodes = {
        "hydrate_context",
        "call_model",
        "execute_tools",
        "verify_grounding",
        "citation_correction",
        "max_steps_fallback",
        "finalize_turn",
    }
    assert expected_nodes.issubset(set(graph.nodes.keys()))

    mermaid = container.orchestrator.get_mermaid_diagram()
    assert "hydrate_context" in mermaid
    assert "call_model" in mermaid
    assert "execute_tools" in mermaid
    assert "verify_grounding" in mermaid
    assert "finalize_turn" in mermaid


def test_max_steps_routes_to_fallback_without_recursion_error(tmp_path: Path) -> None:
    # Even with max_steps=12 (which would exceed LangGraph's default recursion_limit=25),
    # dynamic recursion_limit ensures our max_steps_fallback node handles exhaustion cleanly.
    infinite_tool_steps = [
        LLMResponse(
            tool_calls=[
                ToolCall(
                    id=f"call_{i}",
                    name="list_plans",
                    arguments_raw="{}",
                )
            ]
        )
        for i in range(15)
    ]
    container = build_container(
        _make_settings(tmp_path / "max_steps.db", max_agent_steps=12),
        llm_client=ScriptedLLMClient(infinite_tool_steps),
    )
    session = container.session_repo.create()

    result = container.orchestrator.handle_turn(
        session_id=session.session_id,
        user_message="What plans do you offer?",
    )

    assert len(result.tool_trace) == 12
    assert "step limit" in result.reply.lower()
    assert result.degraded is False


def test_citation_correction_node_retries_once_and_expands_valid_tag(tmp_path: Path) -> None:
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="search_support_docs",
                        arguments_raw=json.dumps({"query": "photos won't text MMS APN"}),
                    )
                ]
            ),
            # Invalid citation tag -> triggers citation_correction node
            LLMResponse(content="Check your APN settings [S99]."),
            # Corrected answer with valid citation tag
            LLMResponse(content="Check your APN settings [S1]."),
        ]
    )
    container = build_container(_make_settings(tmp_path / "cite.db"), llm_client=llm)
    session = container.session_repo.create()

    result = container.orchestrator.handle_turn(
        session_id=session.session_id,
        user_message="My photos won't send over text.",
    )

    assert len(llm.calls) == 3
    assert len(result.citations) == 1
    assert "[S1]" not in result.reply
    assert "[S99]" not in result.reply
    assert "[tech_support_manual.md § " in result.reply


def test_llm_outage_mid_turn_routes_to_degraded_finalize_preserving_tool_outcome(
    tmp_path: Path,
) -> None:
    def _fail_step(_messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> LLMResponse:
        raise RuntimeError("Upstream 503 outage")

    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c_lookup",
                        name="lookup_customer",
                        arguments_raw=json.dumps({"customer_id": "C1002"}),
                    )
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c_pay",
                        name="send_payment_request",
                        arguments_raw=json.dumps({"bill_id": "B1005"}),
                    )
                ]
            ),
            _fail_step,
        ]
    )
    container = build_container(_make_settings(tmp_path / "degraded.db"), llm_client=llm)
    session = container.session_repo.create()

    result = container.orchestrator.handle_turn(
        session_id=session.session_id,
        user_message="I'm C1002, initiate payment for B1005.",
    )

    assert result.degraded is True
    assert result.customer_id == "C1002"
    assert "B1005" in result.reply
    assert result.workflow_state is not None
    assert result.workflow_state["state"] == "AWAITING_CONFIRMATION"
