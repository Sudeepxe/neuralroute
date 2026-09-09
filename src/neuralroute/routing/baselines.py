"""Baseline routing policies used as comparison points for NeuralRoute's
learned policy (see section 5 and the benchmark matrix in section 49).
"""

from __future__ import annotations

import random

from neuralroute.routing.context import RoutingContext
from neuralroute.routing.decision import RoutingDecision
from neuralroute.routing.policy import RoutingPolicy
from neuralroute.simulation.types import SimulatedRequest, TaskType


def _no_eligible_decision(
    request: SimulatedRequest, policy_name: str, config_hash: str, scores
) -> RoutingDecision:
    return RoutingDecision(
        request_id=request.request_id,
        policy_name=policy_name,
        feature_version="n/a",
        config_hash=config_hash,
        selected_model=None,
        predicted_utility=None,
        confidence=None,
        candidates=tuple(scores),
        fallback_triggered=True,
        fallback_reason="no_eligible_candidates",
        constraints_satisfied=False,
    )


class RandomRouter(RoutingPolicy):
    """Selects uniformly at random among eligible candidates."""

    name = "random"

    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)

    def decide(self, request: SimulatedRequest, context: RoutingContext) -> RoutingDecision:
        scores = self._score_candidates(request, context)
        eligible = [s for s in scores if s.eligible]
        if not eligible:
            return _no_eligible_decision(request, self.name, "n/a", scores)
        chosen = self._rng.choice(eligible)
        return RoutingDecision(
            request_id=request.request_id,
            policy_name=self.name,
            feature_version="n/a",
            config_hash="n/a",
            selected_model=chosen.model_id,
            predicted_utility=chosen.utility,
            confidence=None,
            candidates=tuple(scores),
            fallback_triggered=False,
            fallback_reason=None,
            constraints_satisfied=True,
        )


class _ArgBestRouter(RoutingPolicy):
    """Shared logic for Cheapest/Fastest: pick eligible candidate minimizing
    a key derived from its `CandidateScore`."""

    def _key(self, score):
        raise NotImplementedError

    def decide(self, request: SimulatedRequest, context: RoutingContext) -> RoutingDecision:
        scores = self._score_candidates(request, context)
        eligible = [s for s in scores if s.eligible]
        if not eligible:
            return _no_eligible_decision(request, self.name, "n/a", scores)
        chosen = min(eligible, key=self._key)
        return RoutingDecision(
            request_id=request.request_id,
            policy_name=self.name,
            feature_version="n/a",
            config_hash="n/a",
            selected_model=chosen.model_id,
            predicted_utility=chosen.utility,
            confidence=None,
            candidates=tuple(scores),
            fallback_triggered=False,
            fallback_reason=None,
            constraints_satisfied=True,
        )


class CheapestRouter(_ArgBestRouter):
    name = "cheapest"

    def _key(self, score):
        return score.estimated_cost_usd


class FastestRouter(_ArgBestRouter):
    name = "fastest"

    def _key(self, score):
        return score.estimated_latency_s


class StaticRuleRouter(RoutingPolicy):
    """Manually defined difficulty/task-category thresholds -> model tier.

    This is intentionally simple and non-adaptive: it is the "sensible
    hand-written policy" baseline that NeuralRoute's learned policy must beat
    to justify the added ML complexity.
    """

    name = "static_rule"

    _HIGH_STAKES_TASKS = {TaskType.CODE, TaskType.MATH, TaskType.REASONING}

    def _preferred_tier(self, request: SimulatedRequest) -> str:
        difficulty = request.difficulty
        if request.task_type in self._HIGH_STAKES_TASKS:
            difficulty += 0.15
        if request.requires_structured_output:
            difficulty += 0.05
        if difficulty < 0.30:
            return "cheap"
        if difficulty < 0.65:
            return "balanced"
        return "strong"

    def decide(self, request: SimulatedRequest, context: RoutingContext) -> RoutingDecision:
        scores = self._score_candidates(request, context)
        eligible = {s.model_id: s for s in scores if s.eligible}
        if not eligible:
            return _no_eligible_decision(request, self.name, "n/a", scores)

        tier = self._preferred_tier(request)
        tier_order = ["cheap", "balanced", "strong"]
        by_tier = {p.tier: p.model_id for p in context.candidates}
        start = tier_order.index(tier)
        chosen_id = None
        for t in tier_order[start:] + tier_order[:start]:
            model_id = by_tier.get(t)
            if model_id in eligible:
                chosen_id = model_id
                break
        if chosen_id is None:
            chosen_id = next(iter(eligible))
        chosen = eligible[chosen_id]
        return RoutingDecision(
            request_id=request.request_id,
            policy_name=self.name,
            feature_version="n/a",
            config_hash="n/a",
            selected_model=chosen.model_id,
            predicted_utility=chosen.utility,
            confidence=None,
            candidates=tuple(scores),
            fallback_triggered=False,
            fallback_reason=None,
            constraints_satisfied=True,
        )


class OracleRouter(RoutingPolicy):
    """Upper-bound-only policy: selects using *observed ground-truth*
    quality/cost/latency for each (request, model) pair. Only constructible
    from a precomputed lookup table produced by the evaluation harness — it
    is never wired into the CLI, API, or any live routing path, and must not
    be used as a production policy (section 5).
    """

    name = "oracle"

    def __init__(self, ground_truth: dict[tuple[str, str], tuple[float, float, float, bool]]):
        """`ground_truth[(request_id, model_id)] = (quality, cost_usd, latency_s, success)`"""
        self._ground_truth = ground_truth

    def decide(self, request: SimulatedRequest, context: RoutingContext) -> RoutingDecision:
        from neuralroute.routing.constraints import eligibility_reason
        from neuralroute.routing.utility import compute_utility

        scores = []
        for profile in context.candidates:
            key = (request.request_id, profile.model_id)
            quality, cost, latency, success = self._ground_truth.get(key, (0.0, 0.0, 0.0, False))
            failure_prob = 0.0 if success else 1.0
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
            from neuralroute.routing.decision import CandidateScore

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
        eligible = [s for s in scores if s.eligible]
        if not eligible:
            return _no_eligible_decision(request, self.name, "n/a", scores)
        chosen = max(eligible, key=lambda s: s.utility if s.utility is not None else float("-inf"))
        return RoutingDecision(
            request_id=request.request_id,
            policy_name=self.name,
            feature_version="n/a",
            config_hash="n/a",
            selected_model=chosen.model_id,
            predicted_utility=chosen.utility,
            confidence=1.0,
            candidates=tuple(scores),
            fallback_triggered=False,
            fallback_reason=None,
            constraints_satisfied=True,
        )
