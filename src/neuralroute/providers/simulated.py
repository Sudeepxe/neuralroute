"""`ModelProvider` backed by the deterministic outcome simulator."""

from __future__ import annotations

import asyncio
import random

from neuralroute.inference.errors import ProviderError, ProviderTimeoutError
from neuralroute.providers.base import ModelCapabilities, ModelProvider
from neuralroute.simulation.model_profiles import ModelProfile
from neuralroute.simulation.outcome import run_outcome
from neuralroute.simulation.types import Outcome, SimulatedRequest

# API/demo calls await a (small, capped) fraction of simulated latency so the
# service behaves like a real async system without offline experiments (which
# call `run_outcome` directly, bypassing this provider) taking real time.
_MAX_REAL_SLEEP_S = 2.0
_SLEEP_SCALE = 0.15


class SimulatedProvider(ModelProvider):
    def __init__(
        self,
        profile: ModelProfile,
        seed: int,
        *,
        failure_multiplier: float = 1.0,
        latency_multiplier: float = 1.0,
        quality_shift: float = 0.0,
        real_sleep: bool = True,
    ):
        self.model_id = profile.model_id
        self._profile = profile
        self._rng = random.Random(seed)
        self._failure_multiplier = failure_multiplier
        self._latency_multiplier = latency_multiplier
        self._quality_shift = quality_shift
        self._real_sleep = real_sleep

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            model_id=self.model_id,
            supports_structured_output=True,
            max_context_tokens=32_000,
            tier=self._profile.tier,
        )

    async def invoke(self, request: SimulatedRequest) -> Outcome:
        outcome = run_outcome(
            self._profile,
            request,
            self._rng,
            failure_multiplier=self._failure_multiplier,
            latency_multiplier=self._latency_multiplier,
            quality_shift=self._quality_shift,
        )
        if self._real_sleep:
            await asyncio.sleep(min(outcome.latency_s, _MAX_REAL_SLEEP_S) * _SLEEP_SCALE)
        if outcome.timed_out:
            raise ProviderTimeoutError(f"'{self.model_id}' timed out")
        if not outcome.success:
            raise ProviderError(f"'{self.model_id}' failed: {outcome.failure_reason}")
        return outcome
