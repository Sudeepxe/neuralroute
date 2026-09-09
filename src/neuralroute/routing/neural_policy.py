"""NeuralRoute's learned, confidence-aware routing policy (ADR-005)."""

from __future__ import annotations

from neuralroute.config.routing_config import RouterPolicyConfig
from neuralroute.features.extractor import FeatureExtractor
from neuralroute.models.router_model import RouterModel
from neuralroute.routing.constraints import eligibility_reason
from neuralroute.routing.context import RoutingContext
from neuralroute.routing.decision import CandidateScore, RoutingDecision
from neuralroute.routing.policy import RoutingPolicy
from neuralroute.routing.utility import compute_utility
from neuralroute.simulation.outcome import expected_cost_latency
from neuralroute.simulation.types import SimulatedRequest

# Prediction std above which we treat confidence as effectively zero. Chosen
# from the empirical std distribution observed in evidence/ablations runs
# (see docs/adr/ADR-005-confidence-strategy.md).
_CONFIDENCE_STD_SCALE = 0.18


class NeuralRoutePolicy(RoutingPolicy):
    def __init__(
        self,
        model: RouterModel,
        config: RouterPolicyConfig,
        extractor: FeatureExtractor | None = None,
    ):
        self._model = model
        self._config = config
        self._extractor = extractor or FeatureExtractor()
        # Instance attribute (not a fixed class attribute): two policy
        # instances built from configs with different `policy_name`s (e.g.
        # a cost-constrained variant) must be distinguishable everywhere
        # `.name` is used as a dict/group-by key (evaluation frames,
        # experiment result dicts) — a shared class-level name previously
        # caused same-named variants to silently overwrite each other.
        self.name = config.policy_name

    def decide(self, request: SimulatedRequest, context: RoutingContext) -> RoutingDecision:
        x = self._extractor.to_array(request)
        scores: list[CandidateScore] = []
        predictions: dict[str, tuple[float, float]] = {}

        for profile in context.candidates:
            cost, latency = expected_cost_latency(profile, request)
            failure_prob = context.failure_probability_for(profile)
            health = context.health_for(profile.model_id)

            if profile.model_id in self._model.known_model_ids:
                pred = self._model.predict(profile.model_id, x)
                quality = pred.mean
                predictions[profile.model_id] = (pred.mean, pred.std)
            else:
                quality = 0.0
                predictions[profile.model_id] = (0.0, 1.0)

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

        eligible = [s for s in scores if s.eligible]
        if not eligible:
            return RoutingDecision(
                request_id=request.request_id,
                policy_name=self.name,
                feature_version=self._extractor.version,
                config_hash=self._config.config_hash(),
                selected_model=None,
                predicted_utility=None,
                confidence=None,
                candidates=tuple(scores),
                fallback_triggered=True,
                fallback_reason="no_eligible_candidates",
                constraints_satisfied=False,
            )

        best = max(eligible, key=lambda s: s.utility if s.utility is not None else float("-inf"))
        _, best_std = predictions[best.model_id]
        confidence = max(0.0, min(1.0, 1.0 - best_std / _CONFIDENCE_STD_SCALE))

        if confidence < self._config.confidence_threshold:
            fallback = self._safest_eligible(eligible, context)
            return RoutingDecision(
                request_id=request.request_id,
                policy_name=self.name,
                feature_version=self._extractor.version,
                config_hash=self._config.config_hash(),
                selected_model=fallback.model_id,
                predicted_utility=fallback.utility,
                confidence=confidence,
                candidates=tuple(scores),
                fallback_triggered=True,
                fallback_reason="low_confidence",
                constraints_satisfied=True,
            )

        return RoutingDecision(
            request_id=request.request_id,
            policy_name=self.name,
            feature_version=self._extractor.version,
            config_hash=self._config.config_hash(),
            selected_model=best.model_id,
            predicted_utility=best.utility,
            confidence=confidence,
            candidates=tuple(scores),
            fallback_triggered=False,
            fallback_reason=None,
            constraints_satisfied=True,
        )

    @staticmethod
    def _safest_eligible(eligible: list[CandidateScore], context: RoutingContext) -> CandidateScore:
        """Confidence-fallback strategy: prefer the strongest eligible model
        (highest declared quality tier) rather than trust a low-confidence
        utility estimate (section 29)."""
        tier_rank = {p.model_id: p.tier for p in context.candidates}
        order = {"cheap": 0, "balanced": 1, "strong": 2}
        return max(eligible, key=lambda s: order.get(tier_rank.get(s.model_id, "cheap"), 0))
