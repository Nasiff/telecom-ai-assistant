"""Simulated external payment gateway with durable ledger, retries, circuit breaker, and fault modes."""

from __future__ import annotations

import random
import threading
import time
from enum import Enum
from typing import Protocol

from pydantic import BaseModel

from src.db.repositories import GatewayLedgerRepository


class FaultMode(str, Enum):
    NONE = "NONE"
    TRANSIENT_503 = "TRANSIENT_503"
    HARD_OUTAGE = "HARD_OUTAGE"
    TIMEOUT_AFTER_COMMIT = "TIMEOUT_AFTER_COMMIT"


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class PaymentGatewayError(Exception):
    """Base error for simulated external payment gateway failures."""

    def __init__(self, message: str, *, error_code: str = "SERVICE_UNAVAILABLE", retries: int = 0) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.retries = retries


class ServiceUnavailableError(PaymentGatewayError):
    """Raised when the gateway returns HTTP 503 or is in HARD_OUTAGE."""


class PaymentGatewayTimeoutError(PaymentGatewayError):
    """Raised when a charge times out after committing to the external ledger."""


class CircuitBreakerOpenError(PaymentGatewayError):
    """Raised immediately when the circuit breaker is OPEN."""


class PaymentReceipt(BaseModel):
    receipt_id: str
    idempotency_key: str
    customer_id: str
    bill_id: str
    amount: float
    committed_at: str
    replayed: bool = False
    attempts: int = 1


class CircuitBreaker:
    """Thread-safe three-state circuit breaker (CLOSED -> OPEN -> HALF_OPEN)."""

    def __init__(self, *, failure_threshold: int = 3, cooldown_seconds: float = 30.0) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    def _state_unlocked(self) -> CircuitState:
        if self._state == CircuitState.OPEN and self._opened_at is not None:
            if time.monotonic() - self._opened_at >= self.cooldown_seconds:
                self._state = CircuitState.HALF_OPEN
        return self._state

    @property
    def state(self) -> CircuitState:
        with self._lock:
            return self._state_unlocked()

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive_failures

    def allow_request(self) -> bool:
        with self._lock:
            return self._state_unlocked() != CircuitState.OPEN

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None
            self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            if self._state == CircuitState.HALF_OPEN or self._consecutive_failures >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()

    def reset(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None
            self._state = CircuitState.CLOSED


class PaymentGateway(Protocol):
    """Protocol for external payment processor integrations."""

    def charge(
        self,
        *,
        idempotency_key: str,
        customer_id: str,
        bill_id: str,
        amount: float,
    ) -> PaymentReceipt: ...

    def lookup_receipt(
        self, *, idempotency_key: str, record_circuit: bool = True
    ) -> PaymentReceipt | None: ...

    def configure_fault(
        self,
        mode: FaultMode | str,
        *,
        transient_failures: int | None = None,
        reset_circuit: bool = False,
    ) -> None: ...

    @property
    def fault_mode(self) -> FaultMode: ...

    @property
    def circuit_state(self) -> CircuitState: ...


class SimulatedPaymentGateway:
    """External payment processor simulation backed strictly by simulated_gateway_ledger.

    Never reads or modifies the local telecom `bills` table.
    """

    def __init__(
        self,
        ledger_repo: GatewayLedgerRepository,
        *,
        fault_mode: FaultMode | str = FaultMode.NONE,
        transient_failures: int = 2,
        retry_max_attempts: int = 3,
        retry_base_delay_seconds: float = 0.05,
        circuit_failure_threshold: int = 3,
        circuit_cooldown_seconds: float = 30.0,
    ) -> None:
        self.ledger_repo = ledger_repo
        self._fault_mode = FaultMode(fault_mode)
        self._transient_failures = max(0, transient_failures)
        self._transient_remaining = self._transient_failures
        self._fault_lock = threading.Lock()
        self.retry_max_attempts = max(1, retry_max_attempts)
        self.retry_base_delay_seconds = max(0.0, retry_base_delay_seconds)
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=circuit_failure_threshold,
            cooldown_seconds=circuit_cooldown_seconds,
        )

    @property
    def fault_mode(self) -> FaultMode:
        with self._fault_lock:
            return self._fault_mode

    @property
    def circuit_state(self) -> CircuitState:
        return self.circuit_breaker.state

    def configure_fault(
        self,
        mode: FaultMode | str,
        *,
        transient_failures: int | None = None,
        reset_circuit: bool = False,
    ) -> None:
        with self._fault_lock:
            self._fault_mode = FaultMode(mode)
            if transient_failures is not None:
                self._transient_failures = max(0, transient_failures)
            self._transient_remaining = self._transient_failures
        if reset_circuit:
            self.circuit_breaker.reset()

    def lookup_receipt(
        self, *, idempotency_key: str, record_circuit: bool = True
    ) -> PaymentReceipt | None:
        """Query the external ledger for an existing committed charge without creating one.

        Raises PaymentGatewayError if the gateway is currently unavailable so callers never
        mistake an unreachable processor for a confirmed non-charge.
        """
        if not self.circuit_breaker.allow_request():
            raise CircuitBreakerOpenError(
                "Payment gateway circuit breaker is OPEN; cannot verify remote charge status.",
                error_code="CIRCUIT_OPEN",
                retries=0,
            )
        with self._fault_lock:
            mode = self._fault_mode
        if mode == FaultMode.HARD_OUTAGE:
            if record_circuit:
                self.circuit_breaker.record_failure()
            raise ServiceUnavailableError(
                "Payment gateway unavailable (HTTP 503 - HARD_OUTAGE); cannot verify charge status."
            )
        entry = self.ledger_repo.get_by_idempotency_key(idempotency_key)
        if record_circuit:
            self.circuit_breaker.record_success()
        if entry is None:
            return None
        return PaymentReceipt(
            receipt_id=entry.receipt_id,
            idempotency_key=entry.idempotency_key,
            customer_id=entry.customer_id,
            bill_id=entry.bill_id,
            amount=entry.amount,
            committed_at=entry.committed_at,
            replayed=True,
            attempts=1,
        )

    def _execute_single_attempt(
        self,
        *,
        idempotency_key: str,
        customer_id: str,
        bill_id: str,
        amount: float,
    ) -> PaymentReceipt:
        with self._fault_lock:
            mode = self._fault_mode
            should_fail_transient = False
            if mode == FaultMode.TRANSIENT_503 and self._transient_remaining > 0:
                self._transient_remaining -= 1
                should_fail_transient = True

        if mode == FaultMode.HARD_OUTAGE:
            raise ServiceUnavailableError("Payment gateway unavailable (HTTP 503 - HARD_OUTAGE).")

        if should_fail_transient:
            raise ServiceUnavailableError("Payment gateway temporarily unavailable (HTTP 503).")

        if mode == FaultMode.TIMEOUT_AFTER_COMMIT:
            # Commit to external ledger first, then simulate network timeout before returning receipt.
            self.ledger_repo.record_or_replay(
                idempotency_key=idempotency_key,
                customer_id=customer_id,
                bill_id=bill_id,
                amount=amount,
            )
            raise PaymentGatewayTimeoutError(
                "Payment gateway timed out while waiting for charge response.",
                error_code="GATEWAY_TIMEOUT",
            )

        entry, replayed = self.ledger_repo.record_or_replay(
            idempotency_key=idempotency_key,
            customer_id=customer_id,
            bill_id=bill_id,
            amount=amount,
        )
        return PaymentReceipt(
            receipt_id=entry.receipt_id,
            idempotency_key=entry.idempotency_key,
            customer_id=entry.customer_id,
            bill_id=entry.bill_id,
            amount=entry.amount,
            committed_at=entry.committed_at,
            replayed=replayed,
        )

    def charge(
        self,
        *,
        idempotency_key: str,
        customer_id: str,
        bill_id: str,
        amount: float,
    ) -> PaymentReceipt:
        """Charge the external gateway with circuit-breaker checks and bounded backoff retries."""
        if not self.circuit_breaker.allow_request():
            raise CircuitBreakerOpenError(
                "Payment gateway circuit breaker is OPEN due to repeated failures.",
                error_code="CIRCUIT_OPEN",
                retries=0,
            )

        last_error: PaymentGatewayError | None = None
        for attempt in range(1, self.retry_max_attempts + 1):
            if not self.circuit_breaker.allow_request():
                raise CircuitBreakerOpenError(
                    "Payment gateway circuit breaker tripped OPEN during retries.",
                    error_code="CIRCUIT_OPEN",
                    retries=attempt - 1,
                )
            try:
                receipt = self._execute_single_attempt(
                    idempotency_key=idempotency_key,
                    customer_id=customer_id,
                    bill_id=bill_id,
                    amount=amount,
                )
                receipt.attempts = attempt
                self.circuit_breaker.record_success()
                return receipt
            except PaymentGatewayTimeoutError as exc:
                self.circuit_breaker.record_failure()
                exc.retries = attempt - 1
                # Propagate timeout so caller persists FAILED_RETRYABLE and preserves split-brain recovery
                raise exc
            except ServiceUnavailableError as exc:
                self.circuit_breaker.record_failure()
                exc.retries = attempt - 1
                last_error = exc
                if attempt < self.retry_max_attempts and self.circuit_breaker.allow_request():
                    delay = self.retry_base_delay_seconds * (2 ** (attempt - 1))
                    jitter = random.uniform(0.0, delay * 0.25)
                    if delay + jitter > 0:
                        time.sleep(delay + jitter)
                else:
                    break

        assert last_error is not None
        last_error.retries = self.retry_max_attempts - 1
        raise last_error
