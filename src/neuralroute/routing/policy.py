"""`RoutingPolicy` ABC: the common interface for every baseline and for
NeuralRoute's learned policy. `RoutingEngine` (engine.py) is policy-agnostic
and only depends on this interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from neuralroute.routing.context import RoutingContext
from neuralroute.routing.decision import CandidateScore, RoutingDecision
from neuralroute.simulation.outcome import expected_cost_latency, expected_quality
from neuralroute.simulation.types import SimulatedRequest


class RoutingPolicy(ABC):
    name: str

    @abstractmethod
    def decide(self, request: SimulatedRequest, context: RoutingContext) -> RoutingDecision: ...

    def _score_candidates(
        self,
        request: SimulatedRequest,
        context: RoutingContext,
        quality_fn=None,
    ) -> list[CandidateScore]:
        """Shared scoring/eligibility pass. `quality_fn(profile, request)`
        overrides the default noise-free quality estimate (used by the
        learned policy and the oracle)."""
        from neuralroute.routing.constraints import eligibility_reason
        from neuralroute.routing.utility import compute_utility

        scores = []
        for profile in context.candidates:
            cost, latency = expected_cost_latency(profile, request)
            quality = (quality_fn or expected_quality)(profile, request)
            failure_prob = context.failure_probability_for(profile)
            health = context.health_for(profile.model_id)
            reason = eligibility_reason(
                profile,
                context.constraints,
                health,
                estimated_cost_usd=cost,
                estimated_latency_s=latency,
                predicted_quality=quality,
            )
            utility = compute_utility(quality, cost, latency, failure_prob, context.utility_weights)
            scores.append(
                CandidateScore(
                    model_id=profile.model_id,
                    eligible=reason is None,
                    exclusion_reason=reason,
                    predicted_quality=quality,
                    estimated_cost_usd=cost,
                    estimated_latency_s=latency,
                    failure_probability=failure_prob,
                    utility=utility,
                )
            )
        return scores
