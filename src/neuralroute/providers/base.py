"""Provider abstraction. The routing engine and inference layer depend only
on this interface, never on a concrete provider SDK (see ADR-001)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from neuralroute.simulation.types import Outcome, SimulatedRequest


@dataclass(frozen=True)
class ModelCapabilities:
    model_id: str
    supports_structured_output: bool
    max_context_tokens: int
    tier: str


class ModelProvider(ABC):
    """A candidate model endpoint. Implementations: `SimulatedProvider`
    (deterministic local simulation, used everywhere in this repo's
    experiments) and, optionally, real external adapters."""

    model_id: str

    @abstractmethod
    def capabilities(self) -> ModelCapabilities: ...

    @abstractmethod
    async def invoke(self, request: SimulatedRequest) -> Outcome:
        """Execute `request`. Raises `neuralroute.inference.errors.ProviderError`
        subclasses on failure; never raises for a *simulated* quality/cost
        outcome, only for timeout/provider-error conditions."""
        ...
