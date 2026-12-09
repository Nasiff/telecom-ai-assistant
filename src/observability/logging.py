"""Structured JSON logging with trace_id correlation and PII/secret masking."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

_SENSITIVE_KEY_TOKENS = (
    "api_key",
    "apikey",
    "authorization",
    "access_token",
    "refresh_token",
    "auth_token",
    "bearer_token",
    "secret",
    "password",
)
_CARD_NUMBER_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b")


def mask_card_number(raw: str) -> str:
    """Return a masked card/account representation showing only the last 4 digits."""
    digits = re.sub(r"\D", "", raw)
    if len(digits) <= 4:
        return f"****{digits}"
    return f"****{digits[-4:]}"


def sanitize_value(value: Any, key_name: str | None = None) -> Any:
    """Recursively mask sensitive fields, card numbers, and API keys."""
    if key_name:
        lowered = key_name.lower()
        if any(tok in lowered for tok in _SENSITIVE_KEY_TOKENS):
            return "[REDACTED]"
        if "account_number" in lowered or "card_number" in lowered:
            if isinstance(value, str):
                return mask_card_number(value)

    if isinstance(value, dict):
        return {k: sanitize_value(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_value(item, key_name) for item in value]
    if isinstance(value, str):
        masked = _SK_KEY_RE.sub("[REDACTED_API_KEY]", value)
        masked = _BEARER_RE.sub(r"\1[REDACTED]", masked)
        masked = _CARD_NUMBER_RE.sub(lambda m: mask_card_number(m.group(0)), masked)
        return masked
    return value


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with sanitized structured fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": sanitize_value(record.getMessage()),
        }
        extra_fields = getattr(record, "structured", None)
        if isinstance(extra_fields, dict):
            payload.update(sanitize_value(extra_fields))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str = "telecom_assistant") -> logging.Logger:
    """Return a logger configured with structured JSON formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields: Any) -> None:
    """Emit a structured JSON event with automatic PII and secret masking."""
    logger.log(level, event, extra={"structured": {"event": event, **fields}})
