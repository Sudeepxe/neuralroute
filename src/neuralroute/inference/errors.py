"""Failure classification for the inference layer."""

from __future__ import annotations

from enum import StrEnum


class FailureKind(StrEnum):
    TIMEOUT = "timeout"
    PROVIDER_ERROR = "provider_error"
    CIRCUIT_OPEN = "circuit_open"
    CANCELLED = "cancelled"
    DEADLINE_EXCEEDED = "deadline_exceeded"


class ProviderError(Exception):
    """Raised by a `ModelProvider` when a request fails at the provider."""

    def __init__(self, message: str, kind: FailureKind = FailureKind.PROVIDER_ERROR):
        super().__init__(message)
        self.kind = kind


class ProviderTimeoutError(ProviderError):
    def __init__(self, message: str = "provider call timed out"):
        super().__init__(message, kind=FailureKind.TIMEOUT)


class DeadlineExceededError(ProviderError):
    """The caller's time limit ran out before any attempt succeeded."""

    def __init__(self, model_id: str, deadline_s: float, last_error: Exception | None):
        super().__init__(
            f"deadline of {deadline_s}s reached for model '{model_id}': {last_error}",
            kind=FailureKind.DEADLINE_EXCEEDED,
        )
        self.model_id = model_id
        self.deadline_s = deadline_s
        self.last_error = last_error


class CircuitOpenError(ProviderError):
    def __init__(self, model_id: str):
        super().__init__(
            f"circuit breaker open for model '{model_id}'", kind=FailureKind.CIRCUIT_OPEN
        )
        self.model_id = model_id


class RetriesExhaustedError(ProviderError):
    def __init__(self, model_id: str, attempts: int, last_error: Exception | None):
        super().__init__(
            f"retries exhausted for model '{model_id}' after {attempts} attempt(s): {last_error}"
        )
        self.model_id = model_id
        self.attempts = attempts
        self.last_error = last_error
