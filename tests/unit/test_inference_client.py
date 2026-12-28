"""Inference-layer failure/chaos tests (section 38): timeout, provider
error, retries-exhausted, and circuit-open behavior must never crash the
caller — they must raise a typed, catchable error or return a normal result.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from neuralroute.inference.client import ModelClient, RetryPolicy
from neuralroute.inference.errors import (
    CircuitOpenError,
    DeadlineExceededError,
    FailureKind,
    ProviderError,
    RetriesExhaustedError,
)
from neuralroute.inference.health import HealthRegistry
from neuralroute.providers.base import ModelCapabilities, ModelProvider
from neuralroute.simulation.types import Outcome, SimulatedRequest, TaskType


def _request() -> SimulatedRequest:
    return SimulatedRequest(
        request_id="r1",
        task_type=TaskType.QA,
        difficulty=0.3,
        length_tokens=100,
        requires_structured_output=False,
        ambiguity=0.1,
        multi_step=False,
        num_instructions=1,
        requested_output_tokens=50,
        domain="general",
    )


class _AlwaysFailsProvider(ModelProvider):
    model_id = "flaky"

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            model_id=self.model_id,
            supports_structured_output=True,
            max_context_tokens=1000,
            tier="cheap",
        )

    async def invoke(self, request: SimulatedRequest) -> Outcome:
        raise ProviderError("simulated permanent failure")


class _AlwaysHangsProvider(ModelProvider):
    model_id = "hangs"

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            model_id=self.model_id,
            supports_structured_output=True,
            max_context_tokens=1000,
            tier="cheap",
        )

    async def invoke(self, request: SimulatedRequest) -> Outcome:
        await asyncio.sleep(10)
        raise AssertionError("should have been cancelled by timeout")


class _MalformedProvider(ModelProvider):
    """Raises an unexpected, non-ProviderError exception — simulates a
    malformed/buggy provider response. The client must not let this crash
    silently past a bounded number of attempts."""

    model_id = "malformed"
    calls = 0

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            model_id=self.model_id,
            supports_structured_output=True,
            max_context_tokens=1000,
            tier="cheap",
        )

    async def invoke(self, request: SimulatedRequest) -> Outcome:
        self.calls += 1
        raise ValueError("malformed provider payload")


@pytest.mark.asyncio
async def test_retries_are_bounded_and_raise_typed_error():
    registry = HealthRegistry()
    client = ModelClient(
        _AlwaysFailsProvider(), registry, RetryPolicy(max_attempts=3, base_backoff_s=0.001)
    )
    with pytest.raises(RetriesExhaustedError) as exc_info:
        await client.execute(_request())
    assert exc_info.value.attempts == 3


@pytest.mark.asyncio
async def test_timeout_is_enforced_and_does_not_hang():
    registry = HealthRegistry()
    client = ModelClient(
        _AlwaysHangsProvider(),
        registry,
        RetryPolicy(max_attempts=1, timeout_s=0.05),
    )
    with pytest.raises(RetriesExhaustedError):
        await client.execute(_request())


@pytest.mark.asyncio
async def test_circuit_opens_after_repeated_failures_and_blocks_further_calls():
    registry = HealthRegistry()
    provider = _AlwaysFailsProvider()
    client = ModelClient(provider, registry, RetryPolicy(max_attempts=1, base_backoff_s=0.001))

    for _ in range(5):
        with pytest.raises(RetriesExhaustedError):
            await client.execute(_request())

    with pytest.raises(CircuitOpenError):
        await client.execute(_request())


@pytest.mark.asyncio
async def test_unexpected_exception_from_provider_does_not_crash_client_uncaught():
    """A malformed/buggy provider that raises something other than
    ProviderError must still go through bounded retries and surface as a
    typed `RetriesExhaustedError`, not propagate an arbitrary exception type
    past the client and crash the caller (e.g. the API route handler)."""
    registry = HealthRegistry()
    provider = _MalformedProvider()
    client = ModelClient(provider, registry, RetryPolicy(max_attempts=2, base_backoff_s=0.001))

    with pytest.raises(RetriesExhaustedError) as exc_info:
        await client.execute(_request())
    assert provider.calls == 2
    assert isinstance(exc_info.value.last_error, ValueError)


class _FailsThenHangsProvider(_AlwaysHangsProvider):
    """Fails at once until `failures` runs out, then hangs."""

    def __init__(self, failures: int):
        self.failures = failures
        self.calls = 0

    async def invoke(self, request: SimulatedRequest) -> Outcome:
        self.calls += 1
        if self.calls <= self.failures:
            raise ProviderError("simulated failure")
        return await super().invoke(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_retries", [0, 1, 4])
async def test_max_retries_sets_the_number_of_attempts(max_retries):
    client = ModelClient(
        _AlwaysFailsProvider(), HealthRegistry(), RetryPolicy(max_attempts=3, base_backoff_s=0.0)
    )
    with pytest.raises(RetriesExhaustedError) as exc_info:
        await client.execute(_request(), max_retries=max_retries)
    assert exc_info.value.attempts == max_retries + 1


@pytest.mark.asyncio
async def test_deadline_stops_a_slow_call_without_blaming_the_model():
    registry = HealthRegistry()
    client = ModelClient(_AlwaysHangsProvider(), registry, RetryPolicy(timeout_s=5.0))
    start = time.monotonic()
    with pytest.raises(DeadlineExceededError) as exc_info:
        await client.execute(_request(), deadline_s=0.05)
    assert time.monotonic() - start < 2.0
    assert exc_info.value.kind == FailureKind.DEADLINE_EXCEEDED
    assert registry.get("hangs").snapshot().failure_count == 0


@pytest.mark.asyncio
async def test_deadline_covers_retries_and_keeps_real_failures():
    registry = HealthRegistry()
    provider = _FailsThenHangsProvider(failures=1)
    client = ModelClient(provider, registry, RetryPolicy(base_backoff_s=0.0))
    with pytest.raises(DeadlineExceededError) as exc_info:
        await client.execute(_request(), deadline_s=0.05)
    assert provider.calls == 2
    assert isinstance(exc_info.value.last_error, ProviderError)
    assert registry.get("hangs").snapshot().failure_count == 1


@pytest.mark.asyncio
async def test_deadline_is_not_spent_waiting_for_a_retry_that_cannot_happen():
    client = ModelClient(_AlwaysFailsProvider(), HealthRegistry(), RetryPolicy(base_backoff_s=2.0))
    start = time.monotonic()
    with pytest.raises(DeadlineExceededError):
        await client.execute(_request(), deadline_s=1.0)
    assert time.monotonic() - start < 0.9


@pytest.mark.asyncio
async def test_provider_timeout_still_counts_against_the_model():
    registry = HealthRegistry()
    client = ModelClient(_AlwaysHangsProvider(), registry, RetryPolicy(timeout_s=0.02))
    with pytest.raises(RetriesExhaustedError):
        await client.execute(_request(), max_retries=0, deadline_s=5.0)
    assert registry.get("hangs").snapshot().failure_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["deadline", "cancelled"])
async def test_an_abandoned_probe_does_not_lock_the_model_out(how):
    clock = {"t": 0.0}
    registry = HealthRegistry(clock=lambda: clock["t"])
    client = ModelClient(_FailsThenHangsProvider(failures=5), registry)
    for _ in range(5):
        with pytest.raises(RetriesExhaustedError):
            await client.execute(_request(), max_retries=0)
    clock["t"] = 5.0
    if how == "deadline":
        with pytest.raises(DeadlineExceededError):
            await client.execute(_request(), deadline_s=0.02)
    else:
        call = asyncio.create_task(client.execute(_request()))
        await asyncio.sleep(0.02)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
    assert registry.get("hangs").circuit.allow_request()
