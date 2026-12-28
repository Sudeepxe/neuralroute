"""`ModelClient`: wraps a `ModelProvider` with timeout, bounded retries with
exponential backoff, cancellation, and circuit-breaker integration.

This is the only place in NeuralRoute that calls a provider directly. The
routing engine calls `ModelClient.execute`, never a provider.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from neuralroute.inference.errors import (
    CircuitOpenError,
    DeadlineExceededError,
    ProviderError,
    RetriesExhaustedError,
)
from neuralroute.inference.health import HealthRegistry
from neuralroute.providers.base import ModelProvider
from neuralroute.simulation.types import Outcome, SimulatedRequest


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_backoff_s: float = 0.05
    max_backoff_s: float = 2.0
    timeout_s: float = 5.0


class ModelClient:
    def __init__(
        self,
        provider: ModelProvider,
        health_registry: HealthRegistry,
        retry_policy: RetryPolicy | None = None,
    ):
        self._provider = provider
        self._health = health_registry.get(provider.model_id)
        self._retry_policy = retry_policy or RetryPolicy()

    async def execute(
        self,
        request: SimulatedRequest,
        *,
        max_retries: int | None = None,
        deadline_s: float | None = None,
    ) -> Outcome:
        """Call the provider, retrying failures.

        `max_retries` replaces the retry policy's attempt count for this call:
        0 means one attempt. `deadline_s` bounds the whole call, including
        every attempt and the waits between them. An attempt cut short by the
        caller's deadline is not held against the model, because a caller with
        an impatient deadline must not be able to open its circuit for everyone.
        """
        policy = self._retry_policy
        max_attempts = policy.max_attempts if max_retries is None else max_retries + 1
        give_up_at = None if deadline_s is None else time.monotonic() + deadline_s
        if not self._health.circuit.allow_request():
            raise CircuitOpenError(self._provider.model_id)

        last_error: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            start = time.monotonic()
            timeout_s = policy.timeout_s
            cut_by_deadline = False
            if give_up_at is not None and give_up_at - start < timeout_s:
                timeout_s = max(0.0, give_up_at - start)
                cut_by_deadline = True
            try:
                async with asyncio.timeout(timeout_s) as limit:
                    outcome = await self._provider.invoke(request)
            except asyncio.CancelledError:
                self._health.circuit.release_probe()
                raise
            except TimeoutError as exc:
                if cut_by_deadline and limit.expired():
                    assert deadline_s is not None
                    self._health.circuit.release_probe()
                    raise DeadlineExceededError(
                        self._provider.model_id, deadline_s, last_error or exc
                    ) from exc
                last_error = exc
                self._health.record(success=False, latency_s=time.monotonic() - start)
            except ProviderError as exc:
                last_error = exc
                self._health.record(success=False, latency_s=time.monotonic() - start)
            except Exception as exc:  # noqa: BLE001
                # A provider is untrusted external code (real adapters wrap
                # third-party SDKs); a malformed/unexpected exception must
                # still go through bounded retries and circuit-breaker
                # accounting rather than crashing the caller uncaught
                # (section 38 / property test: malformed provider responses
                # cannot crash the routing engine).
                last_error = exc
                self._health.record(success=False, latency_s=time.monotonic() - start)
            else:
                self._health.record(success=True, latency_s=outcome.latency_s)
                return outcome

            if attempt < max_attempts:
                backoff = min(policy.base_backoff_s * (2 ** (attempt - 1)), policy.max_backoff_s)
                if give_up_at is not None and time.monotonic() + backoff >= give_up_at:
                    assert deadline_s is not None
                    raise DeadlineExceededError(self._provider.model_id, deadline_s, last_error)
                await asyncio.sleep(backoff)

        raise RetriesExhaustedError(self._provider.model_id, max_attempts, last_error)

    def health_snapshot(self):
        return self._health.snapshot()
