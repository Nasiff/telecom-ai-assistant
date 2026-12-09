"""Unit tests for PII/secret log masking and OpenAI-compatible client edge handling."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import openai
import pytest

from src.agent.llm import OpenAICompatibleLLMClient, ScriptedLLMClient
from src.observability.logging import JsonFormatter, mask_card_number, sanitize_value


def test_pii_and_secret_masking() -> None:
    assert mask_card_number("4111-1111-1111-1234") == "****1234"
    assert mask_card_number("5678") == "****5678"

    sanitized = sanitize_value(
        {
            "api_key": "sk-supersecret1234567890",
            "authorization": "Bearer eyJhbGciOiJIUzI1NiJ9.token",
            "card_number": "4111 2222 3333 4444",
            "note": "Contact with key sk-abcdef12345678 and card 5500-0000-0000-9876",
        }
    )
    assert sanitized["api_key"] == "[REDACTED]"
    assert sanitized["authorization"] == "[REDACTED]"
    assert sanitized["card_number"] == "****4444"
    assert "sk-abcdef12345678" not in sanitized["note"]
    assert "5500-0000-0000-9876" not in sanitized["note"]
    assert "****9876" in sanitized["note"]


def test_json_formatter_outputs_sanitized_json() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="turn_completed",
        args=(),
        exc_info=None,
    )
    record.structured = {
        "trace_id": "trace_abc",
        "llm_api_key": "sk-secretkey999999",
        "access_token": "tok_secret_value",
        "token_usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        "customer_id": "C1002",
    }
    rendered = json.loads(formatter.format(record))
    assert rendered["trace_id"] == "trace_abc"
    assert rendered["llm_api_key"] == "[REDACTED]"
    assert rendered["access_token"] == "[REDACTED]"
    assert rendered["token_usage"] == {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125}
    assert rendered["customer_id"] == "C1002"


def test_openai_client_retries_transient_errors_and_parses_tool_calls_and_usage() -> None:
    client = OpenAICompatibleLLMClient(
        model="gpt-4o-mini",
        api_key="test-key",
        max_retries=2,
        retry_base_delay_seconds=0.001,
    )

    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    rate_limit_err = openai.RateLimitError(
        "Rate limit hit",
        response=httpx.Response(429, request=req),
        body=None,
    )
    server_err = openai.InternalServerError(
        "Upstream 503",
        response=httpx.Response(503, request=req),
        body=None,
    )
    ok_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="call_123",
                            function=SimpleNamespace(
                                name="lookup_customer",
                                arguments='{"customer_id": "C1002"}',
                            ),
                        )
                    ],
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=150, completion_tokens=30, total_tokens=180),
    )

    mock_create = MagicMock(side_effect=[rate_limit_err, server_err, ok_resp])
    client._client.chat.completions.create = mock_create  # type: ignore[method-assign]

    result = client.complete([{"role": "user", "content": "Hi"}], tools=[])
    assert mock_create.call_count == 3
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "lookup_customer"
    assert result.tool_calls[0].arguments_raw == '{"customer_id": "C1002"}'
    assert result.usage is not None
    assert result.usage.total_tokens == 180


def test_openai_client_does_not_retry_non_retryable_client_errors() -> None:
    client = OpenAICompatibleLLMClient(
        model="gpt-4o-mini",
        api_key="test-key",
        max_retries=2,
        retry_base_delay_seconds=0.001,
    )
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    bad_req = openai.BadRequestError(
        "Invalid payload",
        response=httpx.Response(400, request=req),
        body=None,
    )
    mock_create = MagicMock(side_effect=bad_req)
    client._client.chat.completions.create = mock_create  # type: ignore[method-assign]

    with pytest.raises(openai.BadRequestError):
        client.complete([{"role": "user", "content": "Hi"}], tools=[])
    assert mock_create.call_count == 1


def test_interactive_mock_client_supports_plans_lookup_and_payment_commands() -> None:
    mock_llm = ScriptedLLMClient()

    plans_call = mock_llm.complete([{"role": "user", "content": "What plans do you offer?"}], [])
    assert plans_call.tool_calls and plans_call.tool_calls[0].name == "list_plans"

    unverified_pay = mock_llm.complete([{"role": "user", "content": "Pay my overdue bill"}], [])
    assert not unverified_pay.tool_calls
    assert "verify" in (unverified_pay.content or "").lower()

    lookup_call = mock_llm.complete([{"role": "user", "content": "I am C1002, check my account"}], [])
    assert lookup_call.tool_calls and lookup_call.tool_calls[0].name == "lookup_customer"
