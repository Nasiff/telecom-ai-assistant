"""Application configuration via environment variables and defaults."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_SYSTEM_CLOCK_TOKENS = {"today", "system", "now"}


class Settings(BaseSettings):
    """Typed runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    llm_mode: Literal["openai", "mock"] = Field(default="mock", alias="LLM_MODE")
    llm_base_url: str | None = Field(default=None, alias="LLM_BASE_URL")
    llm_api_key: str | None = Field(default=None, alias="LLM_API_KEY")
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    llm_timeout_seconds: float = Field(default=30.0, alias="LLM_TIMEOUT_SECONDS")

    # Corpus baseline date grounded in data/main_policy.md ("2025-02-25 12:08:00 EST").
    # Set REFERENCE_DATE=today (or system) to track the live wall-clock date.
    reference_date: date = Field(default=date(2025, 2, 25), alias="REFERENCE_DATE")
    reference_date_mode: Literal["fixed", "system"] = Field(default="fixed")

    # Paths
    db_path: Path = Field(default=Path("./telecom_support.db"), alias="DB_PATH")
    data_dir: Path = Field(default=Path("./data"), alias="DATA_DIR")

    # Payment gateway resilience & fault injection
    payment_fault_mode: str = Field(default="NONE", alias="PAYMENT_FAULT_MODE")
    payment_transient_failures: int = Field(default=2, alias="PAYMENT_TRANSIENT_FAILURES")
    payment_retry_max_attempts: int = Field(default=3, alias="PAYMENT_RETRY_MAX_ATTEMPTS")
    payment_retry_base_delay_seconds: float = Field(
        default=0.05, alias="PAYMENT_RETRY_BASE_DELAY_SECONDS"
    )
    payment_circuit_failure_threshold: int = Field(
        default=3, alias="PAYMENT_CIRCUIT_FAILURE_THRESHOLD"
    )
    payment_circuit_cooldown_seconds: float = Field(
        default=30.0, alias="PAYMENT_CIRCUIT_COOLDOWN_SECONDS"
    )

    # Agent loop & context limits
    max_agent_steps: int = Field(default=10, alias="MAX_AGENT_STEPS")
    max_history_messages: int = Field(default=20, alias="MAX_HISTORY_MESSAGES")

    # API server
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")

    @model_validator(mode="before")
    @classmethod
    def _resolve_system_clock(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        for key in ("REFERENCE_DATE", "reference_date"):
            raw = data.get(key)
            if isinstance(raw, str) and raw.strip().lower() in _SYSTEM_CLOCK_TOKENS:
                updated = dict(data)
                updated[key] = date.today()
                updated["reference_date_mode"] = "system"
                return updated
        return data

    @field_validator("reference_date", mode="before")
    @classmethod
    def _parse_reference_date(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().lower() in _SYSTEM_CLOCK_TOKENS:
            return date.today()
        return value

    @field_validator("llm_base_url", mode="before")
    @classmethod
    def _fallback_base_url(cls, value: str | None) -> str | None:
        if value:
            return value
        return os.getenv("OPENAI_BASE_URL") or None

    @field_validator("llm_api_key", mode="before")
    @classmethod
    def _fallback_api_key(cls, value: str | None) -> str | None:
        if value:
            return value
        return os.getenv("OPENAI_API_KEY") or None

    @property
    def db_toml_path(self) -> Path:
        return self.data_dir / "db.toml"

    @property
    def main_policy_path(self) -> Path:
        return self.data_dir / "main_policy.md"

    @property
    def tech_support_manual_path(self) -> Path:
        return self.data_dir / "tech_support_manual.md"


def get_settings(**overrides: object) -> Settings:
    """Construct a Settings instance with optional overrides."""
    return Settings(**overrides)  # type: ignore[arg-type]
